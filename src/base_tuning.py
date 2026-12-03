"""
HYPERPARAMETER TUNING FOR THE BASE MODELS

[TUNE] REWRITTEN for the current base-model list in training_validation.py
(xgb, lgb, cat, rf, enet, mlp, lgb_sqrt, gam, lasso). The whole tuning loop changed, so every part is commented.

What changed compared with the previous version, and why:
  1. Every model is tuned inside the SAME pipeline it has in training_validation.py (neighbourhood encoder,
     its own encoder / scaler / imputer, early stopping for the boosters, its own target scale). Before, every
     model was tuned inside one generic TargetEncoder + StandardScaler pipeline, so the settings were being
     chosen for a different model from the one that is actually trained.
  2. The search is scored on RMSE in DOLLARS. Each pipeline already converts its predictions back to dollars,
     so the models are fitted on dollars here and the ordinary RMSE scorer is used.
  3. The search runs on the 30,000-row subsample. (The previous version built the subsample but then fitted on
     the full X_train.)
  4. The folds keep rows with identical features together (same grouping as the stacking folds), so a duplicate
     row cannot be in both the training part and the validation part of a fold.
  5. The number of trees is no longer tuned for the boosters: early stopping chooses it.
  6. The current settings are part of every grid, and the output compares the best settings with the current ones.

HOW TO READ THE RESULTS (important, because the search uses 30,000 rows and the final model ~13 times more):
  - Dollar RMSE on a small sample is decided by a handful of very expensive homes, so it is noisy. A change is
    only worth making if the best settings beat the current ones in every fold and by a clear margin.
  - Settings that control how complex the model is (tree depth, number of leaves, minimum rows per leaf, the
    penalty strength alpha) depend on the amount of data. A small sample favours simpler models, so the best
    value found here is a starting point and the full data usually supports a somewhat more complex model.
    Settings that are fractions or shapes (colsample_bytree, max_features, l1_ratio, the layer sizes) carry
    over to the full data more reliably.
  - The 20% test set is never used here, so it stays an honest final check.
"""

import time
import numpy as np
import pandas as pd
import joblib
import sklearn
import category_encoders as ce
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, RidgeCV, Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer, OneHotEncoder, PolynomialFeatures, QuantileTransformer
from sklearn.compose import TransformedTargetRegressor, ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from helpers import NeighborhoodEncoder, EarlyStopping, safe_expm1
from paths import PREPROCESSED, PREPROCESSED_EXTRA, RESULTS_DIR

TUNING_RESULTS = RESULTS_DIR / "tuning_results.csv"

sklearn.set_config(transform_output="pandas")  # the pipelines select columns by name, so steps must pass DataFrames

# ---------------------------------------------------------------------------------------------
# settings for the search
# ---------------------------------------------------------------------------------------------
N_SUB = 100_000      # rows in the tuning subsample
N_FOLDS = 3         # folds of cross-validation for every candidate setting
N_PARALLEL = 8      # candidates fitted at the same time, for the models that only use one CPU core each
# models to tune in this run (delete names to skip them; the slow ones are cat, rf and xgb)
MODELS_TO_TUNE = ['xgb', 'lgb', 'cat', 'rf', 'enet', 'mlp', 'lgb_sqrt', 'gam', 'lasso']

# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------
X_train, X_test, y_train, y_test, df, df_imp_agg = joblib.load(PREPROCESSED)
X_unlabeled, dup_groups = joblib.load(PREPROCESSED_EXTRA)  # dup_groups: id shared by rows with identical features

cat_cols = X_train.select_dtypes(exclude=['number', 'bool']).columns.tolist()  # text columns (for CatBoost / one-hot)

# ---------------------------------------------------------------------------------------------
# stratified subsample (unchanged except that the size is now the N_SUB setting above)
# ---------------------------------------------------------------------------------------------
strat_cols = ['SPECIAL_DIST', 'MAP_INFO_1', 'MAP_INFO_2']

# 1. combine the 3 columns into a single stratification key (missing values become the text 'MISSING')
strata = (
    X_train[strat_cols]
    .fillna('MISSING')
    .astype(str)
    .agg('_'.join, axis=1)
)

# 2. merge the combinations that occur only once into the largest bucket so train_test_split won't error
counts = strata.value_counts()
strata = strata.where(strata.map(counts) >= 2, counts.idxmax())

# 3. draw the stratified subsample
X_train_sub, _, y_train_sub, _ = train_test_split(
    X_train,
    y_train,
    train_size=N_SUB,
    stratify=strata,
    random_state=42,
)

# [TUNE] y_train is log1p(price). The pipelines below predict dollars, so they are fitted and scored on dollars.
y_sub_dollars = np.expm1(y_train_sub)

# [TUNE] folds for the search: rows with identical features stay in the same fold (same idea as the stacking folds)
cv_splits = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
                 .split(X_train_sub, groups=dup_groups.loc[X_train_sub.index]))

# ---------------------------------------------------------------------------------------------
# the base models and their pipelines
# [TUNE] This section is a COPY of the model list and build_base_model() in training_validation.py, so that each
# model is tuned exactly as it is trained. If you change a model or its pipeline there, make the same change here.
# ---------------------------------------------------------------------------------------------
unwrapped_models = [
    ('xgb', xgb.XGBRegressor(n_estimators=3000, max_depth=9, learning_rate=0.05, random_state=42, objective='reg:squarederror')),
    ('lgb', lgb.LGBMRegressor(n_estimators=3000, max_depth=9, learning_rate=0.05, random_state=42, importance_type='gain', verbose=-1)),
    ('cat', CatBoostRegressor(n_estimators=800, depth=6, learning_rate=0.1, max_ctr_complexity=1, random_seed=42, verbose=False)),
    ('rf', RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42, n_jobs=-1)),
    ('enet', ElasticNet(alpha=0.01, l1_ratio=0.9, random_state=42)),
    ('mlp', MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, random_state=42)),
    ('lgb_sqrt', lgb.LGBMRegressor(n_estimators=3000, max_depth=9, learning_rate=0.03, random_state=42, importance_type='gain', verbose=-1)),
    ('gam', RidgeCV()),
    ('lasso', Lasso(alpha=0.0005, max_iter=5000, random_state=42)),
]

boosters = {'xgb', 'lgb', 'cat', 'lgb_sqrt'}        # wrapped in EarlyStopping
needs_impute = {'rf', 'enet', 'mlp', 'gam'}         # cannot take missing values
target_scale = {'lgb_sqrt': 'sqrt'}                 # every other model is trained on log1p(price)

spline_cols = ['LOG_LIVING', 'LOG_LOT', 'ACT_AGE', 'EFF_YR_BUILT', 'LIVING_VS_NBHD',
               'NB_MEAN_MAP_INFO_1_MAP_INFO_2', 'NB_RESID_MAP_INFO_2']
interaction_cols = ['LOG_LIVING', 'LOG_LOT', 'ACT_AGE', 'CDU_SCORE', 'AMENITY_COUNT', 'NB_MEAN_MAP_INFO_2']

def impute_and_scale():
    return [('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]

def build_base_model(name, model):
    steps = [('nbhd', NeighborhoodEncoder())]

    if name == 'cat':
        pass
    elif name == 'lasso':
        steps.append(('onehot', ColumnTransformer([
            ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=100), cat_cols),
            ('num', Pipeline(impute_and_scale()), make_column_selector(dtype_include=['number', 'bool'])),
            ('inter', Pipeline(impute_and_scale() + [('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))]), interaction_cols),
        ]).set_output(transform='default')))
    else:
        steps += [('encoder', ce.TargetEncoder()), ('scaler', StandardScaler())]
        if name == 'mlp':
            steps[-1] = ('scaler', QuantileTransformer(output_distribution='normal', n_quantiles=200, random_state=42))
        if name in needs_impute:
            steps.append(('imputer', SimpleImputer(strategy='median')))
        if name == 'gam':
            steps.append(('splines', ColumnTransformer(
                [('spline', SplineTransformer(n_knots=8, knots='quantile'), spline_cols)], remainder='passthrough')))

    if name in boosters:
        model = EarlyStopping(model, cat_features=cat_cols if name == 'cat' else None)
    steps.append(('model', model))
    model_pipeline = Pipeline(steps)

    scale = target_scale.get(name, 'log')
    if scale == 'raw':
        return model_pipeline
    if scale == 'sqrt':
        return TransformedTargetRegressor(regressor=model_pipeline, func=np.sqrt, inverse_func=np.square, check_inverse=False)
    return TransformedTargetRegressor(regressor=model_pipeline, func=np.log1p, inverse_func=safe_expm1, check_inverse=False)

# ---------------------------------------------------------------------------------------------
# [TUNE] the grids: the values to try for each model
# A name without "__" is a setting of the model itself (it is written the same way as in unwrapped_models).
# A name with "__" is a setting of an earlier pipeline step, written as step__(sub-step__)setting.
# Every grid contains the model's current value, so the table shows whether a change is an improvement.
# ---------------------------------------------------------------------------------------------
param_grids = {
    # Boosters: n_estimators is NOT tuned. It is only an upper limit; early stopping decides how many trees are
    # used. The learning rate is not tuned either: with early stopping a smaller rate is rarely worse, only slower.
    'xgb': {                                    # 12 candidates
        'max_depth': [6, 9, 12],                # depth of each tree (deeper = more complex)
        'min_child_weight': [1, 5],             # minimum weight of rows in a leaf (larger = smoother)
        'colsample_bytree': [0.7, 1.0],         # share of the columns each tree may use
    },
    'lgb': {                                    # 18 candidates
        'num_leaves': [31, 63, 127],            # leaves per tree: LightGBM's main complexity setting
        'min_child_samples': [10, 20, 40],      # minimum rows in a leaf
        'colsample_bytree': [0.7, 1.0],
    },
    'lgb_sqrt': {                               # 18 candidates (same grid as lgb, different target scale)
        'num_leaves': [31, 63, 127],
        'min_child_samples': [10, 20, 40],
        'colsample_bytree': [0.7, 1.0],
    },
    'cat': {                                    # 9 candidates
        'depth': [4, 6, 8],
        'l2_leaf_reg': [1, 3, 10],              # L2 penalty on the leaf values
    },
    'rf': {                                     # 18 candidates. n_estimators is not tuned: more trees never hurt, they only cost time
        'max_depth': [15, 25, None],            # None = grow each tree until its leaves are pure
        'min_samples_leaf': [1, 3, 5],
        'max_features': [0.33, 1.0],            # share of the columns tried at each split (1.0 = all = bagged trees)
    },
    'enet': {                                   # 15 candidates
        'alpha': [0.001, 0.003, 0.01, 0.03, 0.1],   # overall penalty strength
        'l1_ratio': [0.1, 0.5, 0.9],                # share of the penalty that is lasso (the rest is ridge)
    },
    'mlp': {                                    # 18 candidates
        'hidden_layer_sizes': [(64, 32), (128, 64), (128, 64, 32)],
        'alpha': [0.0001, 0.001, 0.01],         # L2 penalty on the weights
        'learning_rate_init': [0.001, 0.003],
    },
    'gam': {                                    # 8 candidates
        'splines__spline__n_knots': [4, 6, 8, 12],   # flexibility of each smooth curve
        # RidgeCV picks its own penalty from the list it is given, so what is tuned is the list it may choose from
        'alphas': [(0.1, 1.0, 10.0), (1.0, 10.0, 100.0, 1000.0)],
    },
    'lasso': {                                  # 6 candidates
        'alpha': [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005],
        # the one-hot min_frequency (100) is deliberately not tuned here: it is a count of homes, so its best
        # value on 30,000 rows says nothing about its best value on the full training set
    },
}

# XGBoost and CatBoost do not report the library's default for a setting that was not given when the model was
# created. These are those defaults, so the "current" row can still be found in the results.
library_defaults = {
    'xgb': {'min_child_weight': 1, 'colsample_bytree': 1.0},
    'cat': {'l2_leaf_reg': 3},
}

# models that already use every CPU core for one fit: their candidates are fitted one after another.
# The others use one core per fit, so N_PARALLEL of their candidates are fitted at the same time.
multi_threaded = {'xgb', 'lgb', 'lgb_sqrt', 'cat', 'rf'}

def full_param_name(name, estimator, short):
    """Turn a short grid name into the full name GridSearchCV needs, by adding the names of the wrappers the
    setting sits inside: 'regressor' (the target transform) -> 'model' (last pipeline step)
    -> 'model' again for boosters (the model inside the EarlyStopping wrapper)."""
    prefix = 'regressor__' if isinstance(estimator, TransformedTargetRegressor) else ''
    if '__' in short:                 # a setting of an earlier pipeline step, e.g. 'splines__spline__n_knots'
        return prefix + short
    if name in boosters:
        return prefix + 'model__model__' + short
    return prefix + 'model__' + short

# ---------------------------------------------------------------------------------------------
# [TUNE] the tuning loop
# ---------------------------------------------------------------------------------------------
all_results = []    # one table per model: every candidate with its CV RMSE
summary = []        # one line per model: current settings vs best settings

for name, model in unwrapped_models:
    if name not in MODELS_TO_TUNE:
        continue
    print(f"Tuning {name.upper()}...")
    start_time = time.time()

    # the model inside its real pipeline, and its grid with the full parameter names
    estimator = build_base_model(name, model)
    short_names = list(param_grids[name])
    full_names = {short: full_param_name(name, estimator, short) for short in short_names}
    grid = {full_names[short]: values for short, values in param_grids[name].items()}

    # the model's current value of every setting in the grid
    set_params = estimator.get_params()
    current = {}
    for short in short_names:
        value = set_params.get(full_names[short])
        if value is None:   # not reported by the library (or genuinely None, e.g. no limit on the depth of a forest)
            value = library_defaults.get(name, {}).get(short)
        current[short] = value

    search = GridSearchCV(
        estimator=estimator,
        param_grid=grid,
        cv=cv_splits,                               # the grouped folds built above (the same folds for every candidate)
        scoring='neg_root_mean_squared_error',      # RMSE in dollars (sklearn maximises scores, hence "neg")
        n_jobs=1 if name in multi_threaded else N_PARALLEL,
        refit=False,                                # only the scores are needed; the final model is trained in training_validation.py
        error_score='raise',                        # stop with the real error if a candidate fails, instead of a silent NaN
        verbose=1,
    )
    search.fit(X_train_sub, y_sub_dollars)

    # one row per candidate: its settings (short names), mean CV RMSE, and the RMSE in each fold
    cv = search.cv_results_
    fold_rmse = -np.column_stack([cv[f'split{i}_test_score'] for i in range(N_FOLDS)])   # rows = candidates, columns = folds
    # each candidate's settings under their short names, exactly as they are written in the grid
    candidates = [{short: params[full_names[short]] for short in short_names} for params in cv['params']]
    table = pd.DataFrame({'params': [str(candidate) for candidate in candidates]})
    table['cv_rmse'] = fold_rmse.mean(axis=1)
    table['fold_sd'] = fold_rmse.std(axis=1)        # spread of the RMSE across the folds
    table['fit_seconds'] = cv['mean_fit_time']
    table['is_current'] = [all(candidate[short] == current[short] for short in short_names) for candidate in candidates]

    best = int(table['cv_rmse'].idxmin())
    order = table['cv_rmse'].sort_values().index
    shown = list(order[:5]) + [i for i in table.index[table['is_current']] if i not in order[:5]]   # top 5 + the current settings
    print(table.loc[shown].round({'cv_rmse': 0, 'fold_sd': 0, 'fit_seconds': 1}).to_string())

    # compare the best candidate with the current settings fold by fold. Every candidate is scored on the same
    # folds, so "better in all folds" is much stronger evidence than a lower average alone.
    line = {'model': name, 'best_cv_rmse': table.loc[best, 'cv_rmse'],
            'best_params': candidates[best]}
    if table['is_current'].any():
        cur = int(table.index[table['is_current']][0])
        line['current_cv_rmse'] = table.loc[cur, 'cv_rmse']
        line['improvement'] = table.loc[cur, 'cv_rmse'] - table.loc[best, 'cv_rmse']
        line['folds_better'] = f"{int((fold_rmse[best] < fold_rmse[cur]).sum())} of {N_FOLDS}"
        print(f"Current {name.upper()} settings: ${line['current_cv_rmse']:,.0f}   best: ${line['best_cv_rmse']:,.0f}   "
              f"improvement: ${line['improvement']:,.0f}   (best is better in {line['folds_better']} folds)")
    else:
        print(f"The current {name.upper()} settings {current} are not in the grid, so there is no comparison.")
    print(f"Best {name.upper()} Params: {line['best_params']}")
    print(f"Time taken: {(time.time() - start_time) / 60:.2f} minutes\n")
    print("-" * 50)
    summary.append(line)

    # save after every model, so a long run that is interrupted still leaves its finished results on disk
    table.insert(0, 'model', name)
    all_results.append(table)
    pd.concat(all_results).to_csv(TUNING_RESULTS, index=False)   # was: joblib.dump((tuner), 'temp.joblib'), which kept only the last model

# ---------------------------------------------------------------------------------------------
# [TUNE] summary of the whole run
# To use a result: copy the value into the model's line in unwrapped_models in training_validation.py
# (for the gam, n_knots is in build_base_model() and alphas goes into RidgeCV(alphas=...)).
# ---------------------------------------------------------------------------------------------
print(f"\nSummary ({N_FOLDS}-fold CV RMSE in dollars on a {N_SUB:,}-row subsample)")
print("-" * 50)
print(pd.DataFrame(summary).drop(columns='best_params').round(0).to_string(index=False))
for line in summary:
    print(f"{line['model'].upper():<9} best params: {line['best_params']}")
print(f"\nAll candidates are saved in {TUNING_RESULTS}")
