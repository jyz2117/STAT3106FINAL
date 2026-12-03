import pandas as pd
import numpy as np
import category_encoders as ce
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import StackingRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.neural_network import MLPRegressor
from sklearn.svm import LinearSVR
import joblib
import sklearn
from sklearn.compose import TransformedTargetRegressor, ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import SplineTransformer, OneHotEncoder, PolynomialFeatures, QuantileTransformer
from sklearn.preprocessing import TargetEncoder
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.model_selection import GroupKFold, KFold
from helpers import NeighborhoodEncoder, KeepOOF, safe_expm1, SegmentedMeta
from helpers import AssessorFormula, OffsetLGBM
from sklearn.base import clone
from paths import PREPROCESSED, PREPROCESSED_EXTRA, MODEL, JOBLIB_DIR

sklearn.set_config(transform_output="pandas")

X_train, X_test, y_train, y_test, df, df_imp_agg = joblib.load(PREPROCESSED)
X_unlabeled, dup_groups = joblib.load(PREPROCESSED_EXTRA) # dup info

cat_cols = X_train.select_dtypes(exclude=['number', 'bool']).columns.tolist() # [P2] text columns (for CatBoost / one-hot)

unwrapped_models = [
    ('xgb', xgb.XGBRegressor(n_estimators=3960, max_depth=9, learning_rate=0.05, random_state=42, objective='reg:squarederror')),
    ('lgb', lgb.LGBMRegressor(n_estimators=11660, max_depth=9, learning_rate=0.05, random_state=42, importance_type='gain', verbose=-1)),
    ('cat', CatBoostRegressor(n_estimators=880, depth=6, learning_rate=0.1, max_ctr_complexity=1, random_seed=42, verbose=False,
                              cat_features=tuple(cat_cols))),
    #('rf', RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)),
    #('enet', ElasticNet(alpha=0.01, l1_ratio=0.9, random_state=42)),
    ('mlp', MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=42)),
    ('lgb_sqrt', lgb.LGBMRegressor(n_estimators=12760, max_depth=9, learning_rate=0.03, random_state=42, importance_type='gain', verbose=-1)),
    ('gam', RidgeCV()),                                              # additive spline model (Lecture 11)
    ('lasso', Lasso(alpha=0.0005, max_iter=5000, random_state=42)),  # lasso on one-hot features + interactions (Lecture 9)
    ('lgb_tweedie', lgb.LGBMRegressor(n_estimators=7370, max_depth=9, learning_rate=0.05, random_state=42, importance_type='gain', verbose=-1,
                                      objective='tweedie', tweedie_variance_power=1.5)),
    ('lgb_resid', lgb.LGBMRegressor(n_estimators=5610, max_depth=9, learning_rate=0.05, random_state=42, importance_type='gain', verbose=-1)),
]

# model speciifc wrapping
needs_impute = {'rf', 'enet', 'mlp', 'svm', 'gam', 'lgb_linear'} # cannot nnatively take missing values
target_scale = {'lgb_raw': 'raw', 'lgb_sqrt': 'sqrt', 'lgb_gamma': 'raw', 'lgb_tweedie': 'raw'} # trained on logp1(Y)  ([TWEEDIE] raw: trained on dollars)

# columns for GAM
spline_cols = ['LOG_LIVING', 'LOG_LOT', 'ACT_AGE', 'EFF_YR_BUILT', 'LIVING_VS_NBHD',
               'NB_MEAN_MAP_INFO_1_MAP_INFO_2', 'NB_RESID_MAP_INFO_2']

# pairwise for lasso
interaction_cols = ['LOG_LIVING', 'LOG_LOT', 'ACT_AGE', 'CDU_SCORE', 'AMENITY_COUNT', 'NB_MEAN_MAP_INFO_2']

def impute_and_scale(): # impute and scale to be added to pipeline
    return [('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]

def build_base_model(name, model):
    steps = [('nbhd', NeighborhoodEncoder())] # neigborhood encoder from helpers.py for all models

    if name == 'cat':
        pass # catboost can handle text natively
    elif name == 'lgb_resid': # generate base estimate, target encoding, and then offsetLGBM
        steps += [('formula', AssessorFormula(target='log1p')),
                  ('encoder', ColumnTransformer(
                      [('te', TargetEncoder(target_type='continuous',
                                            cv=KFold(5, shuffle=True, random_state=42)), cat_cols)],
                      remainder='passthrough', verbose_feature_names_out=False))]
        model = OffsetLGBM(model)
    elif name == 'lasso': # one hot, pool small groups, scaler, lasso interactions
        steps.append(('onehot', ColumnTransformer([
            ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=100), cat_cols),
            ('num', Pipeline(impute_and_scale()), make_column_selector(dtype_include=['number', 'bool'])),
            ('inter', Pipeline(impute_and_scale() + [('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))]), interaction_cols),
        ]).set_output(transform='default')))
    else:
        steps += [('encoder', ColumnTransformer(
                      [('te', TargetEncoder(target_type='continuous',
                                            cv=KFold(5, shuffle=True, random_state=42)), cat_cols)],
                      remainder='passthrough', verbose_feature_names_out=False)),
                  ('scaler', StandardScaler())]
        if name == 'mlp': # quantiletransformer gets rid of extreme outliers by mapping to normal dist,
                          # as large feats disproportionately effect MLP
            steps[-1] = ('scaler', QuantileTransformer(output_distribution='normal', n_quantiles=200, random_state=42)) # steps[-1] isolates preprocess
        if name in needs_impute:
            steps.append(('imputer', SimpleImputer(strategy='median'))) # models that need imputing
        if name == 'lgb_linear':
            steps[-1] = ('imputer', SimpleImputer(strategy='median', add_indicator=True))
        if name == 'gam': # spline cols from before for GAM, doesn't make sense to fit splines on every feature
            steps.append(('splines', ColumnTransformer(
                [('spline', SplineTransformer(n_knots=8, knots='quantile'), spline_cols)], remainder='passthrough')))

    steps.append(('model', model))
    model_pipeline = Pipeline(steps) # create final pipeline for train

    scale = target_scale.get(name, 'log')
    if scale == 'raw':
        return model_pipeline
    if scale == 'sqrt':
        return TransformedTargetRegressor(regressor=model_pipeline, func=np.sqrt, inverse_func=np.square, check_inverse=False)
    return TransformedTargetRegressor(regressor=model_pipeline, func=np.log1p, inverse_func=safe_expm1, check_inverse=False)

base_models = [
    (name, build_base_model(name, model))
    for name, model in unwrapped_models
]

# ensure duplicates are in the same fold
cv_splits = list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(X_train, groups=dup_groups.loc[X_train.index]))

# gets indexes (from enumerate) in the model list of lgb and lgb_sqrt, for the meta learner
meta_ref_cols = [i for i, (name, _) in enumerate(base_models) if name in ('lgb', 'lgb_sqrt')]

stacking_ensemble = StackingRegressor(
    estimators=base_models,
    final_estimator=KeepOOF(SegmentedMeta(
        ref_cols=meta_ref_cols, quantile=0.98 # see helpers.py
    )),
    cv=cv_splits,
    n_jobs=1
)

pipeline = Pipeline([
    ('ensemble', stacking_ensemble)
])

pipeline.fit(X_train, np.expm1(y_train)) # fit on dollars instead of log dollars

model = pipeline

# joblib.dump(model, JOBLIB_DIR / "no_drop_model.joblib")
joblib.dump(model, MODEL)
model = joblib.load(MODEL)








            ### performance on labeled test set

model = joblib.load(MODEL)

y_pred_orig = model.predict(X_test)
y_pred_log = np.log1p(np.clip(y_pred_orig, 0, None))

rmse_log = np.sqrt(mean_squared_error(y_test, y_pred_log))
print(f"Test RMSE (Log Scale): {rmse_log:.4f}")

y_test_orig = np.expm1(y_test)
rmse_orig = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
print(f"Test RMSE (Original Scale): ${rmse_orig:,.2f}")


    # base model performance on labeled test set

ensemble = model.named_steps['ensemble']

y_test_orig = np.expm1(y_test)

print("Base Model Performance on X_test (Original Scale):")
print("-" * 50)

test_preds = {} 
for name, base_model in ensemble.named_estimators_.items():
    y_pred_orig = base_model.predict(X_test)
    test_preds[name] = y_pred_orig
    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    print(f"{name.upper():<5} RMSE: ${rmse:,.2f}")

pipeline_pred_orig = model.predict(X_test)
meta_rmse = np.sqrt(mean_squared_error(y_test_orig, pipeline_pred_orig))
print("-" * 50)
print(f"META  RMSE: ${meta_rmse:,.2f}")


            ### 5 fold cv evaluation

meta = ensemble.final_estimator_
oof = pd.DataFrame(meta.oof_, columns=list(ensemble.named_estimators_.keys()), index=X_train.index)
y_train_orig = pd.Series(meta.y_, index=X_train.index)

print("\n5-fold CV on the training set (Original Scale) and stacking weights:")
print("-" * 50)
high_weights = getattr(meta.model_, 'coef_high_', meta.coef_) # (same as coef_ for a single-weight meta-learner)
for name, weight, high_weight in zip(oof.columns, meta.coef_, high_weights):
    rmse = np.sqrt(mean_squared_error(y_train_orig, oof[name]))
    print(f"{name.upper():<9} CV RMSE: ${rmse:>12,.2f}   weight: {weight:.3f}   weight (top 2%): {high_weight:.3f}")
oof_meta = pd.Series(meta.predict(meta.oof_), index=X_train.index)
print("-" * 50)

nested_scores = []
for seed in range(5):
    nested_pred = np.empty(len(oof))
    for tr, va in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(oof, groups=dup_groups.loc[X_train.index]):
        nested_pred[va] = clone(meta.model).fit(meta.oof_[tr], meta.y_[tr]).predict(meta.oof_[va])
    nested_scores.append(np.sqrt(mean_squared_error(meta.y_, nested_pred)))
print(f"{'META':<9} CV RMSE: ${np.mean(nested_scores):>12,.2f}   (nested CV, sd across 5 repeats ${np.std(nested_scores):,.0f})")







# [COLLIN] ADDED: collinearity of the base learners' predictions.
# The meta-learner is a linear regression whose "features" are the base models' predictions. When two base
# models predict almost the same thing, the regression cannot tell them apart, so the weight can move freely
# between them (the weights become unstable and hard to interpret) and the second model adds little.
# Three measures, each computed on the dollar scale because that is what the meta-learner is fitted on:
#   1. correlation of the PREDICTIONS  -- always high, because every model is predicting the same price
#   2. correlation of the ERRORS (prediction - true price) -- the more useful one for stacking: models whose
#      errors are less correlated make different mistakes, and that is what a blend can average away
#   3. VIF (variance inflation factor) of each model = 1 / (1 - R^2), where R^2 comes from regressing that
#      model's predictions on all the other models' predictions. VIF = 1 means the model is unrelated to the
#      others; above ~10 is the usual rule of thumb for strong collinearity. A very high VIF means the other
#      models can already reproduce this one almost exactly.
#   plus the condition number of the standardised prediction matrix (one overall figure; above ~30 = strong).
def collinearity_report(title, preds, y_true):
    preds = pd.DataFrame(preds)                              # one column per base model, in dollars
    errors = preds.sub(np.asarray(y_true), axis=0)           # each model's error on each home
    corr = preds.corr()                                      # Pearson correlation between the models' predictions
    # the diagonal of the inverse correlation matrix is exactly 1 / (1 - R^2) for each column
    vif = pd.Series(np.diag(np.linalg.inv(corr.to_numpy())), index=preds.columns)
    r2 = 1 - 1 / vif                                         # share of each model explained by the other models
    standardised = (preds - preds.mean()) / preds.std()
    condition_number = np.linalg.cond(standardised.to_numpy())

    print(f"\n{title}")
    print("-" * 50)
    print("Correlation of predictions:")
    print(corr.round(3).to_string())
    print("\nCorrelation of errors (lower = the two models make more different mistakes):")
    print(errors.corr().round(3).to_string())
    print("\nVIF of each base model (and the R^2 of predicting it from the other models):")
    print(pd.DataFrame({'VIF': vif.round(1), 'R2_from_others': r2.round(4)})
          .sort_values('VIF', ascending=False).to_string())
    print(f"\nCondition number of the standardised prediction matrix: {condition_number:,.1f}")

# (a) the out-of-fold predictions on the training set: this is the matrix the meta-learner was actually fitted on
collinearity_report("Collinearity of base-model predictions -- 5-fold CV predictions on the training set",
                    pd.DataFrame(ensemble.final_estimator_.oof_, columns=list(ensemble.named_estimators_.keys())),
                    ensemble.final_estimator_.y_)
# (b) the same check on the held-out test set
collinearity_report("Collinearity of base-model predictions -- held-out test set",
                    pd.DataFrame(test_preds, index=X_test.index), y_test_orig)

