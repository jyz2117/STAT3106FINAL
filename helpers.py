"""
SHARED HELPERS (NEW FILE)

These classes/functions live in their own module (instead of inside training_validation.py) because
joblib can only re-load a saved model if the custom classes it contains are importable from a module --
anything defined in a script's __main__ cannot be un-pickled by submission.py / permutation_importance.py.

Each helper is tagged with the problem it addresses:
  [P1] optimise the metric Kaggle scores (dollar RMSE)
  [P2] location features
  [P6] validation and tuning
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.model_selection import KFold, train_test_split


def safe_expm1(z):
    """inverts log1p, clipped to [$0, ~$108M]"""
    return np.expm1(np.clip(z, 0, 18.5))


# (NeighborhoodEncoder, AssessorFormula)

def _group_key(X, cols):
    """accepts dataframe X and list cols, outputs array where each item is that a rows values 
    joined for the listed columns, separated by |

    used to generate keys at fit time and to lookup keys at prediction

    primarily useful in multi column groups, such as location concatenation"""
    key = X[cols[0]].astype(str)
    for c in cols[1:]:
        key = key + '|' + X[c].astype(str)
    return key.to_numpy()


class _OutOfFoldFeatures(TransformerMixin, BaseEstimator):
    """base class for transformers that add features built from the target without leakage.

    inherits TransformerMixin, BaseEstimator (sklearn transformer: clone / get_params / set_output).
    parent of NeighborhoodEncoder and AssessorFormula, which supply n_splits, random_state and:
        _target(y)     y as the float array _stats expects
        _stats(X, t)   statistics learned from rows X with targets t
        _apply(X, st)  X + new columns built from st

    calculates: training rows get features from statistics fitted on the other internal folds (so no row
    uses its own target); validation / test rows get features from statistics fitted on all training rows.

    methods called elsewhere:
        fit(X, y)            statistics from all rows, stored in st_
        fit_transform(X, y)  training rows: X + new columns, built out-of-fold
        transform(X)         validation / test rows: X + new columns, from st_
    """

    def fit(self, X, y): # self means it can be called as self.fit
        """accepts rows X and targets y.

        returns self, with st_ (statistics from all rows) and n_features_in_ / feature_names_in_.
        """
        # sklearn reads these two from a pipeline's first step (StackingRegressor needs them)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.st_ = self._stats(X, self._target(y))
        return self

    def transform(self, X):
        """accepts rows X. returns X + new columns, built from st_ (validation / test rows)"""
        return self._apply(X, self.st_)

    def fit_transform(self, X, y=None, **fit_params):
        """accepts training rows X and targets y (fit_params ignored).

        returns X + new columns, each row's built from statistics fitted on the other internal folds.
        also calls fit, so st_ is ready for transform.
        """
        self.fit(X, y) # full-data statistics, for transform later
        t = self._target(y)
        # for each internal fold: statistics from the other folds, applied to this fold
        parts = [self._apply(X.iloc[va], self._stats(X.iloc[tr], t[tr]))
                 for tr, va in KFold(self.n_splits, shuffle=True, random_state=self.random_state).split(X)]
        return pd.concat(parts).loc[X.index] # stack the folds, back in X's row order

class NeighborhoodEncoder(_OutOfFoldFeatures):
    """neighborhood target statistics as new columns (prefixed NB_), each shrunk toward the level above.

    inherits _OutOfFoldFeatures (fit / transform / fit_transform; training rows get out-of-fold features).
    used as the 'nbhd' first step of every base model pipeline in training_validation.py and base_tuning.py.

    calculates, for each level CITY -> MAP_INFO_1 -> MAP_INFO_2 -> MAP_INFO_1 x MAP_INFO_2:
        estimate = (n x group mean + k x parent estimate) / (n + k)
        k        = within-group variance / between-group variance, clipped to [1, 200]
        NB_MEAN_<level>   shrunk mean of the target
        NB_RESID_<level>  shrunk mean of the size-adjusted target (target - straight-line fit on size_col)
    at stat_level (MAP_INFO_2) only:
        NB_STD, NB_MEDIAN, NB_COUNT   spread, median, number of training homes
        NB_Q90, NB_Q90_RESID          90th percentile of target / size-adjusted target, shrunk the same way
        NB_MAX_RESID                  highest size-adjusted target (not shrunk)
    small areas borrow from their parent instead of trusting a noisy mean; the top-end columns show how
    high prices in an area go (dollar RMSE is driven by the most expensive homes).

    methods called elsewhere (by the pipeline, all inherited):
        fit(X, y)            statistics from all rows, stored in st_
        fit_transform(X, y)  training rows: X + new columns, built out-of-fold
        transform(X)         validation / test rows: X + new columns, from st_
    """

    def __init__(self, levels=(('CITY',), ('MAP_INFO_1',), ('MAP_INFO_2',), ('MAP_INFO_1', 'MAP_INFO_2')),
                 stat_level=('MAP_INFO_2',), size_col='LOG_LIVING', n_splits=5, random_state=42, quantile=0.9):
        self.levels = levels # group levels, from large to specific, and each shrinks toward the one before
        self.stat_level = stat_level # level that also gets std / median / count / top-end columns
        self.size_col = size_col # size column for the size-adjusted target
        self.n_splits = n_splits # internal folds in fit_transform
        self.random_state = random_state # seed for those folds
        self.quantile = quantile # top-end percentile (None = no top-end columns)

    def __setstate__(self, state):
        """called by joblib when loading. encoders saved before quantile existed load with it off,
        so they make the same columns they were trained on."""
        state = dict(state)
        state.setdefault('quantile', None) # missing -> top-end off
        super().__setstate__(state)

    @staticmethod
    def _target(y):
        """returns y as a float array (already on the models' log scale, used as is)"""
        return np.asarray(y, dtype=float)

    def _size(self, X, fill):
        """accepts X and fill (mean size from fitting). returns size_col as an array, missing values -> fill"""
        s = X[self.size_col].to_numpy(dtype=float)
        return np.where(np.isfinite(s), s, fill)

    def _stats(self, X, y):
        """accepts training rows X and targets y.

        returns a dict:
        global_mean (overall target mean, top of the hierarchy),
        size_fill, slope, intercept (straight-line fit of target on size),
        global_q_y / global_q_r (overall top-end values, if quantile is set),
        tables: per level, each group's count, mean / variance / median of target, mean residual (+ top-end values),
        k: shrinkage strength per level.
        """
        st = {'global_mean': float(np.mean(y))} # overall mean, top of the hierarchy

        # straight-line fit of target on size; residual = size-adjusted price level
        raw = X[self.size_col].to_numpy(dtype=float)
        st['size_fill'] = float(np.nanmean(raw)) # mean size, fills missing sizes
        size = self._size(X, st['size_fill'])
        st['slope'], st['intercept'] = np.polyfit(size, y, 1)
        resid = y - (st['intercept'] + st['slope'] * size) # what size doesn't explain
        if self.quantile is not None: # overall top-end values, top of the top-end hierarchy
            st['global_q_y'] = float(np.quantile(y, self.quantile))
            st['global_q_r'] = float(np.quantile(resid, self.quantile))

        # one table and one k per level
        st['tables'], st['k'] = {}, {}
        for cols in self.levels:
            frame = pd.DataFrame({'key': _group_key(X, cols), 'y': y, 'r': resid}) # each row's group, target, residual
            grp = frame.groupby('key')
            g = grp.agg(n=('y', 'size'), mean_y=('y', 'mean'), var_y=('y', 'var'),
                        median_y=('y', 'median'), mean_r=('r', 'mean'))
            if self.quantile is not None: # per-group top-end values
                g['q_y'] = grp['y'].quantile(self.quantile)
                g['q_r'] = grp['r'].quantile(self.quantile)
                g['max_r'] = grp['r'].max()
            # shrinkage strength k = within-group variance / between-group variance
            within = (g['var_y'].fillna(0) * (g['n'] - 1)).sum() / max(len(frame) - len(g), 1) # pooled within-group variance
            between = max(g['mean_y'].var() - within / g['n'].mean(), 1e-12) # variance of group means minus noise, kept > 0
            st['k'][cols] = float(np.clip(within / between, 1, 200))
            st['tables'][cols] = g
        return st

    def _apply(self, X, st):
        """accepts rows X and st, the dict from _stats.

        returns X with new columns: NB_MEAN_ and NB_RESID_ per level, and at stat_level
        NB_STD, NB_MEDIAN, NB_COUNT (+ NB_Q90, NB_Q90_RESID, NB_MAX_RESID if quantile is set).
        unseen groups (n = 0) keep the parent level's estimate.
        """
        out = pd.DataFrame(index=X.index) # same index as X, so the concat lines up
        # starting estimates, top of the hierarchy
        est = np.full(len(X), st['global_mean'])
        est_r = np.zeros(len(X)) # residuals average 0 overall
        top_end = self.quantile is not None and 'global_q_y' in st # quantile set, and st was fitted with it
        if top_end:
            est_qy = np.full(len(X), st['global_q_y'])
            est_qr = np.full(len(X), st['global_q_r'])
        for cols in self.levels: # coarse -> fine, each shrinks toward the previous estimate
            g = st['tables'][cols].reindex(_group_key(X, cols)) # each row's group stats, NaN if group unseen
            n = g['n'].fillna(0).to_numpy() # unseen group -> n = 0 -> estimate stays the parent's
            k = st['k'][cols]
            est = (n * g['mean_y'].fillna(0).to_numpy() + k * est) / (n + k)
            est_r = (n * g['mean_r'].fillna(0).to_numpy() + k * est_r) / (n + k)
            if top_end: # same shrinkage for the top-end values
                est_qy = (n * g['q_y'].fillna(0).to_numpy() + k * est_qy) / (n + k)
                est_qr = (n * g['q_r'].fillna(0).to_numpy() + k * est_qr) / (n + k)
            name = '_'.join(cols) # e.g. MAP_INFO_1_MAP_INFO_2
            out[f'NB_MEAN_{name}'] = est
            out[f'NB_RESID_{name}'] = est_r
            if cols == tuple(self.stat_level): # extra columns at this level only
                out['NB_STD'] = np.sqrt(g['var_y'].to_numpy()) # NaN if unseen or 1 home
                out['NB_MEDIAN'] = np.where(g['median_y'].isna(), est, g['median_y'].to_numpy()) # shrunk mean if unseen
                out['NB_COUNT'] = n
                if top_end:
                    pct = int(round(self.quantile * 100)) # 0.9 -> 90
                    out[f'NB_Q{pct}'] = est_qy
                    out[f'NB_Q{pct}_RESID'] = est_qr
                    out['NB_MAX_RESID'] = g['max_r'].to_numpy() # NaN if unseen
        return pd.concat([X, out], axis=1) # original columns + new ones


class EarlyStopping(RegressorMixin, BaseEstimator):
    """wraps an XGBoost/LightGBM/CatBoost regressor so it early-stops inside a pipeline.

    inherits RegressorMixin, BaseEstimator (sklearn regressor: clone / get_params / score).
    used in base_tuning.py (the boosters), to find tree counts. training_validation.py now uses fixed
    tree counts instead; kept so models saved with it still load.

    calculates: holds out val_size of the rows it's given (from the fold's training part, never the stacking
    validation fold), trains on the rest, and stops once the held-out error hasn't improved for rounds rounds.

    methods called elsewhere (by the pipeline):
        fit(X, y)    early-stopped model, stored in model_
        predict(X)   model_'s predictions
    """

    def __init__(self, model, val_size=0.1, rounds=50, random_state=42, cat_features=None):
        self.model = model # unfitted booster to wrap
        self.cat_features = cat_features # CatBoost only: text columns it encodes itself
        self.val_size = val_size # share of rows held out to decide when to stop
        self.rounds = rounds # stop after this many rounds without improvement
        self.random_state = random_state # seed for the held-out split

    def fit(self, X, y):
        """accepts rows X and targets y. returns self, with model_ (a fitted copy of model, early-stopped)"""
        X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=self.val_size, random_state=self.random_state)
        self.model_ = clone(self.model) # fresh copy, so model stays unfitted
        kind = type(self.model_).__name__
        # each library takes its early-stopping settings differently
        if kind == 'LGBMRegressor':
            import lightgbm as lgb
            self.model_.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va,
                            callbacks=[lgb.early_stopping(self.rounds, verbose=False)])
        elif kind == 'XGBRegressor':
            self.model_.set_params(early_stopping_rounds=self.rounds)
            self.model_.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        elif kind == 'CatBoostRegressor':
            # cat_features passed here, not to the constructor: sklearn can't clone a CatBoostRegressor given a list
            self.model_.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=self.rounds,
                            cat_features=self.cat_features)
        else:
            raise ValueError(f"EarlyStopping does not know how to early-stop a {kind}")
        return self

    def predict(self, X):
        """accepts rows X. returns model_'s predictions"""
        return self.model_.predict(X)

    @property
    def feature_importances_(self): # the wrapped model's importances (not used by the project scripts)
        return self.model_.feature_importances_


class OffsetLGBM(RegressorMixin, BaseEstimator):
    """wraps an LGBMRegressor so every home starts at X[offset_col] and the trees learn only the correction.

    inherits RegressorMixin, BaseEstimator (sklearn regressor: clone / get_params / score).
    used as the 'model' step of the lgb_resid pipeline in training_validation.py, after AssessorFormula.

    calculates:
        fit:     LightGBM with init_score = FORMULA_OFFSET, so trees fit target - offset
        predict: trees' output + FORMULA_OFFSET (LightGBM's predict doesn't add init_score back)
    the offset must be on the same scale as y (log1p). it also stays in X as an ordinary feature.
    why: trees can't extrapolate to huge lots; the formula's linear land rate can.

    methods called elsewhere (by the pipeline):
        fit(X, y)    fitted LightGBM, stored in model_
        predict(X)   model_'s predictions + offset
    """

    def __init__(self, model, offset_col='FORMULA_OFFSET'):
        self.model = model # unfitted LGBMRegressor
        self.offset_col = offset_col # column of X holding each home's log-scale starting point

    def _offset(self, X):
        """returns offset_col as a float array"""
        return X[self.offset_col].to_numpy(dtype=float)

    def fit(self, X, y):
        """accepts rows X (with offset_col) and targets y. returns self, with model_ (fitted copy of model)"""
        self.model_ = clone(self.model) # fresh copy, so model stays unfitted
        self.model_.fit(X, y, init_score=self._offset(X)) # trees start at the formula
        return self

    def predict(self, X):
        """accepts rows X (with offset_col). returns model_'s predictions + offset"""
        return self.model_.predict(X) + self._offset(X) # add the starting point back

    @property
    def feature_importances_(self): # the wrapped model's importances (not used by the project scripts)
        return self.model_.feature_importances_


class OffsetEarlyStopping(OffsetLGBM):
    """OffsetLGBM, early-stopped like EarlyStopping.

    inherits OffsetLGBM (_offset, predict, feature_importances_).
    not used anywhere now (training_validation.py uses OffsetLGBM with fixed trees); kept so models saved
    with it still load.

    calculates: holds out val_size of the rows, trains on the rest with init_score = offset (on the held-out
    rows too), stops once the held-out error hasn't improved for rounds rounds.
    """

    def __init__(self, model, offset_col='FORMULA_OFFSET', val_size=0.1, rounds=50, random_state=42):
        self.model = model # unfitted LGBMRegressor
        self.offset_col = offset_col # column of X holding each home's log-scale starting point
        self.val_size = val_size # share of rows held out to decide when to stop
        self.rounds = rounds # stop after this many rounds without improvement
        self.random_state = random_state # seed for the held-out split

    def fit(self, X, y):
        """accepts rows X (with offset_col) and targets y. returns self, with model_ (fitted, early-stopped)"""
        import lightgbm as lgb
        off = self._offset(X)
        # split rows, targets and offsets together
        X_tr, X_va, y_tr, y_va, o_tr, o_va = train_test_split(X, y, off, test_size=self.val_size,
                                                              random_state=self.random_state)
        self.model_ = clone(self.model)
        self.model_.fit(X_tr, y_tr, init_score=o_tr, # trees start at the formula
                        eval_X=X_va, eval_y=y_va, eval_init_score=[o_va], # ... on the held-out rows too
                        callbacks=[lgb.early_stopping(self.rounds, verbose=False)])
        return self


class KeepOOF(RegressorMixin, BaseEstimator):
    """wraps the stacking meta-learner and keeps the out-of-fold base-model predictions it was fitted on.

    inherits RegressorMixin, BaseEstimator (sklearn regressor: clone / get_params / score).
    used as StackingRegressor's final_estimator in training_validation.py, around SegmentedMeta.

    calculates: nothing itself. StackingRegressor fits its final estimator on out-of-fold predictions, then
    throws them away; this stores them, so base models get CV scores and the meta-learner gets nested CV
    without a second round of cross-validation.

    methods / attributes used elsewhere (training_validation.py):
        fit(X, y)    by StackingRegressor: stores oof_ and y_, fits model_
        predict(X)   by StackingRegressor, and on oof_ for out-of-fold meta predictions
        oof_, y_     out-of-fold predictions (homes x base models, dollars) and true prices
        model        the unfitted meta-learner, cloned for nested CV
        model_       the fitted meta-learner (coef_high_, cap read from it)
        coef_        model_'s weights
    """

    def __init__(self, model):
        self.model = model # accepts unfitted meta-learner (SegmentedMeta)

    def fit(self, X, y):
        """accepts X (out-of-fold base predictions, one column per model) and y (true prices).
        returns self, with oof_, y_ and model_ (fitted copy of model)"""
        self.oof_ = np.asarray(X)
        self.y_ = np.asarray(y)
        self.model_ = clone(self.model).fit(X, y)
        return self

    def predict(self, X):
        """accepts base predictions X. returns model_'s blended predictions"""
        return self.model_.predict(X)

    @property
    def coef_(self): # model_'s weights
        return self.model_.coef_

    @property
    def intercept_(self): # model_'s intercept (not used by the project scripts)
        return self.model_.intercept_


# ---------------------------------------------------------------------------------------------
# [META] ADDED: two-segment meta-learner (replaces the single non-negative linear regression)
# ---------------------------------------------------------------------------------------------

class SegmentedMeta(RegressorMixin, BaseEstimator):
    """stacking meta-learner with two sets of non-negative weights: one for the homes predicted most
    expensive, one for everyone else.

    inherits RegressorMixin, BaseEstimator (sklearn regressor: clone / get_params / score).
    used inside KeepOOF as StackingRegressor's final_estimator in training_validation.py
    (ref_cols = lgb and lgb_sqrt, quantile = 0.98).

    calculates:
        reference = mean prediction of the ref_cols models (predictions only, never the true price)
        cut_      = quantile of the reference; homes above it are the high segment
        high_ / rest_ = non-negative linear regressions of price on the base predictions, one per segment
        cap (optional): each prediction clipped to within cap x of the reference, before fitting and predicting
    why: most of the squared error is the most expensive homes, and their best blend differs from
    everyone else's; with one set of weights, a few hundred mansions decide everyone's weights.

    methods / attributes used elsewhere (through KeepOOF, in training_validation.py):
        fit(X, y)    by KeepOOF, and on clones for nested CV
        predict(X)   by KeepOOF, and on clones for nested CV
        coef_        weights for everyone else (rest_)
        coef_high_   weights for the high segment (high_)
        cap          read to report how many homes were capped
    """

    def __init__(self, ref_cols=(0,), quantile=0.98, cap=None):
        self.ref_cols = ref_cols # columns of X averaged into the reference prediction
        self.quantile = quantile # reference quantile that splits off the high segment
        self.cap = cap # max factor a prediction may differ from the reference (None = no cap)

    def __setstate__(self, state):
        """called by joblib when loading. models saved before cap existed load with it off."""
        state = dict(state)
        state.setdefault('cap', None) # missing -> no cap
        super().__setstate__(state)

    def _reference(self, X):
        """accepts base predictions X. returns each home's mean prediction from the ref_cols models"""
        return np.asarray(X)[:, list(self.ref_cols)].mean(axis=1)

    def _capped(self, X):
        """accepts base predictions X. returns X with every column clipped to [reference / cap, reference x cap]
        (X unchanged if cap is None)"""
        X = np.asarray(X, dtype=float)
        if self.cap is None:
            return X
        ref = self._reference(X)[:, None] # column, so it broadcasts across models
        return np.clip(X, ref / self.cap, ref * self.cap)

    def fit(self, X, y):
        """accepts X (base predictions, one column per model, dollars) and y (true prices).
        returns self, with cut_ (segment threshold), high_ and rest_ (one weight set per segment)"""
        from sklearn.linear_model import LinearRegression
        X, y = np.asarray(X), np.asarray(y)
        self.cut_ = float(np.quantile(self._reference(X), self.quantile)) # dollar threshold between the segments
        high = self._reference(X) > self.cut_ # high segment, chosen before capping
        X = self._capped(X) # weights are fitted on the capped predictions
        self.rest_ = LinearRegression(positive=True).fit(X[~high], y[~high])
        self.high_ = LinearRegression(positive=True).fit(X[high], y[high])
        return self

    def predict(self, X):
        """accepts base predictions X. returns each home's blend, using its segment's weights"""
        X = np.asarray(X)
        high = self._reference(X) > self.cut_
        X = self._capped(X) # and applied to the capped predictions
        out = np.empty(len(X))
        # skip a segment with no homes (LinearRegression can't predict on 0 rows)
        if high.any():
            out[high] = self.high_.predict(X[high])
        if (~high).any():
            out[~high] = self.rest_.predict(X[~high])
        return out

    @property
    def coef_(self): # weights for everyone else (named coef_ so older code still works)
        return self.rest_.coef_

    @property
    def coef_high_(self): # weights for the high segment
        return self.high_.coef_

    @property
    def intercept_(self): # rest_'s intercept (not used by the project scripts)
        return self.rest_.intercept_


# ---------------------------------------------------------------------------------------------
# [FORMULA] ADDED: assessor-formula estimate of the price, and the starting point for a residual model
# ---------------------------------------------------------------------------------------------

class AssessorFormula(_OutOfFoldFeatures):
    """assessor-style price estimate, plus the starting point (FORMULA_OFFSET) for lgb_resid.

    inherits _OutOfFoldFeatures (fit / transform / fit_transform; training rows get out-of-fold features).
    used as the 'formula' step of the lgb_resid pipeline in training_validation.py; OffsetLGBM passes
    FORMULA_OFFSET to LightGBM as init_score, so the trees only learn the correction.

    calculates:
        land      = LAND_BASE[area] + LAND_RATE[area] x lot sqft
        building  = BLDG_RATE[bldg class x MAP_INFO_1] x living sqft x (1 - depreciation) x % complete
        aux       = AUX_RATE x aux area
        FORMULA_EST = land + building + aux
        V3_EST      = typical $ per living sqft (area -> city -> everyone) x living sqft
        FORMULA_OFFSET = log1p(FORMULA_EST) clipped to within band of log1p(V3_EST)
    rates come from a weighted fit on within-area differences (global rates), then ridge
    adjustments per group (shrunk toward global)

    methods called elsewhere (by the pipeline, all inherited):
        fit(X, y)            rates from all rows, stored in st_
        fit_transform(X, y)  training rows: X + new columns, built out-of-fold
        transform(X)         validation / test rows: X + new columns, from st_
    """

    def __init__(self, alpha=20.0, base_alpha=2.0, weight_power=0.5, min_land_rate=0.0, band=0.7, min_area_homes=5,
                 price_clip=(20_000, 60_000_000), target='log1p', n_splits=5, random_state=42):
        self.alpha = alpha # ridge pull of group land/bldg rates toward global rates
        self.base_alpha = base_alpha # lighter ridge pull for area land bases
        self.min_land_rate = min_land_rate # floor on area land rates (None = no floor)
        self.weight_power = weight_power # home weight = price^-weight_power
        self.band = band # max log distance of FORMULA_OFFSET from LOG_V3_EST
        self.min_area_homes = min_area_homes # min homes for an area/city median, else fall back
        self.price_clip = price_clip # (low, high) $ clip for prices and estimates
        self.target = target # scale of y, for converting back to dollars
        self.n_splits = n_splits # internal folds in fit_transform
        self.random_state = random_state # seed for those folds

    # ---- helpers ----

    def _target(self, y):
        """returns y in the target, depends on self.target"""
        y = np.asarray(y, dtype=float)
        if self.target == 'log1p':
            return np.expm1(y)
        if self.target == 'log':
            return np.exp(y)
        if self.target == 'sqrt':
            return np.square(y)
        if self.target == 'raw':
            return y
        raise ValueError(f"unknown target scale {self.target!r}")

    @staticmethod
    def _keys(X):
        """returns group keys for map_info_2, city, and map_info_1 + bldg_class_code"""
        return (_group_key(X, ['MAP_INFO_2']), _group_key(X, ['CITY']), # group key defined above
                _group_key(X, ['BLDG_CLASS_CODE', 'MAP_INFO_1']))

    @staticmethod
    def _inputs(X, lot_fill):
        """accepts AREA_SIZE, TOT_LIVING_AREA_SF, DEPRECIATION_PCT, PCT_COMPLETE and EFFECTIVE_AUX_AREA, and
        lot_fill, which is he overall median lot size from fitting. handles negative/missing values.
        
        returns sqft of a lot (filled with area's median sqft), 
        living square feet * (1 - depreciation %) * (% complete),
        auxillary area, and living sqft.
        """
        lot = X['AREA_SIZE'].astype(float)
        if 'NBX_MED_LOT' in X: # if neighborhood median lot size is in cols of X
            lot = lot.fillna(X['NBX_MED_LOT']) # fill missing with median (neighborhood specific)
        lot = lot.fillna(lot_fill).to_numpy()

        # stats for eff_sf: living * depr_share * complete_share
        living = X['TOT_LIVING_AREA_SF'].astype(float).fillna(0).clip(lower=0).to_numpy()
        depr_share = 1 - X['DEPRECIATION_PCT'].astype(float).fillna(0).clip(0, 100).to_numpy() / 100
        complete_share = X['PCT_COMPLETE'].astype(float).fillna(100).clip(0, 100).to_numpy() / 100

        eff_sf = living * depr_share * complete_share
        # total aux area, 
        aux = X['EFFECTIVE_AUX_AREA'].astype(float).fillna(0).clip(lower=0).to_numpy()
        # arrays (to be turned to columns)
        return lot, eff_sf, aux, living

    @staticmethod
    def _median_table(keys, values, min_n):
        """accepts array of group keys, array of values (one per key), and min_n (home count cutoff for groups)

        returns each group's median value, indexed by group key, discards small groups
        """
        # pair each key with its value, then median and count per group
        g = pd.DataFrame({'k': keys, 'v': values}).groupby('k')['v'].agg(['median', 'size'])
        # drop groups that are too small, keep only the median column
        return g.loc[g['size'] >= min_n, 'median']

    @staticmethod
    def _lookup(table, keys, fallback):
        """accepts: table (series indexed by group key), the keys to look up (one per row), and a
        fallback (a single number or an array, one per row).

        returns an array with each row's value from the table, or the fallback where the key
        isn't in the table (a group not seen in training).
        """
        vals = table.reindex(keys).to_numpy(dtype=float) # one value per row, NaN if key not in table
        return np.where(np.isnan(vals), fallback, vals) # swap the NaNs for the fallback

    # fit rates
    def _stats(self, X, dollars):
        """accepts training rows X and their _target prices, and uses _inputs, _keys,
        _median_table and the settings from __init__.

        returns a dict of everything needed to price a new home:
        lot_fill (overall median lot size),
        land_base and land_rate per area (MAP_INFO_2), land_rate floored at min_land_rate,
        bldg_rate per building class x MAP_INFO_1,
        global land_base / land_rate / bldg_rate (fallbacks for unseen groups),
        aux_rate (one number for everyone),
        ppsf and price: (area table, city table, overall median) of $ per living sqft and of price.
        """
        from scipy import sparse
        from sklearn.linear_model import Ridge

        st = {'lot_fill': float(np.nanmedian(X['AREA_SIZE'].to_numpy(dtype=float)))} # overall median lot, for _inputs
        y = np.clip(dollars, *self.price_clip) # keep extreme prices from dominating
        lot, eff_sf, aux, living = self._inputs(X, st['lot_fill'])
        area_key, city_key, bc_key = self._keys(X)

        # scale everything so a typical home is ~1 (so alpha means the same thing for each kind of rate)
        y_scale = float(np.median(y))
        lot_scale = float(np.median(lot[lot > 0])) if (lot > 0).any() else 1.0 # median of nonzero values, 1 if none
        sf_scale = float(np.median(eff_sf[eff_sf > 0])) if (eff_sf > 0).any() else 1.0
        aux_scale = float(np.median(aux[aux > 0])) if (aux > 0).any() else 1.0
        yn, L, S, A = y / y_scale, lot / lot_scale, eff_sf / sf_scale, aux / aux_scale

        # weights: price^-0.5, so expensive homes don't dominate the fit
        w = y ** (-self.weight_power)
        w = w / w.mean() # average weight of 1
        sw = np.sqrt(w) # weighted least squares = ordinary least squares on rows multiplied by sqrt(weight)

        # turn keys into integer codes (0..number of groups - 1) for indexing
        area, bc = pd.Categorical(area_key), pd.Categorical(bc_key)
        n_area, n_bc, n = len(area.categories), len(bc.categories), len(yn)

        # 1. global rates, comparing homes only within the same area
        # (across areas, big lots are rural and cheap, so a pooled fit gives a negative land rate)
        wsum = np.bincount(area.codes, w, n_area) # total weight per area
        def demean(v): # v minus its weighted area mean
            return v - (np.bincount(area.codes, w * v, n_area) / wsum)[area.codes]
        M = np.column_stack([L, S, A]) # lot, effective sqft, aux area
        Md = np.column_stack([demean(M[:, j]) for j in range(M.shape[1])])
        g, *_ = np.linalg.lstsq(Md * sw[:, None], demean(yn) * sw, rcond=None) # g = [land rate, bldg rate, aux rate]
        resid = yn - M @ g # price left over after the global rates
        g0 = float(np.average(resid, weights=w)) # overall land base
        resid = resid - g0 # what the group adjustments need to explain

        # 2. group adjustments, shrunk toward the global rates by ridge
        # each home gets 3 nonzero columns: its area's base, its area's land rate (x lot), its building group's rate (x sqft)
        base_c = np.sqrt(self.alpha / self.base_alpha) # scaling a column by c divides its penalty by c^2, so bases use base_alpha
        rows = np.concatenate([np.arange(n)] * 3) # each home's row number, 3 times
        cols = np.concatenate([area.codes, n_area + area.codes, 2 * n_area + bc.codes]) # [area bases | area land rates | bldg rates]
        vals = np.concatenate([np.full(n, base_c), L, S]) * np.tile(sw, 3) # weighted, like the global fit
        D = sparse.csr_matrix((vals, (rows, cols)), shape=(n, 2 * n_area + n_bc)) # sparse: mostly zeros
        dev = Ridge(alpha=self.alpha, fit_intercept=False, solver='lsqr', tol=1e-6).fit(D, resid * sw).coef_ # one adjustment per column

        # global rate + group adjustment, scaled back to dollars, one table per rate
        st['land_base'] = pd.Series((g0 + base_c * dev[:n_area]) * y_scale, index=area.categories)
        st['land_rate'] = pd.Series((g[0] + dev[n_area:2 * n_area]) * y_scale / lot_scale, index=area.categories) # $ per lot sqft
        if self.min_land_rate is not None:
            # a negative land rate would make a bigger lot lower the price, backwards for the big-lot homes this is for
            st['land_rate'] = st['land_rate'].clip(lower=self.min_land_rate)
        st['bldg_rate'] = pd.Series((g[1] + dev[2 * n_area:]) * y_scale / sf_scale, index=bc.categories) # $ per effective sqft
        st['global'] = {'land_base': g0 * y_scale, 'land_rate': g[0] * y_scale / lot_scale,
                        'bldg_rate': g[1] * y_scale / sf_scale} # fallbacks for unseen groups
        st['aux_rate'] = float(g[2] * y_scale / aux_scale) # $ per aux sqft, same for everyone

        # typical $ per living sqft (area -> city -> everyone), and typical price for homes with no living area
        has_living = living > 0 # avoid dividing by 0
        ppsf = y[has_living] / living[has_living]
        st['ppsf'] = (self._median_table(area_key[has_living], ppsf, self.min_area_homes),
                      self._median_table(city_key[has_living], ppsf, self.min_area_homes),
                      float(np.median(ppsf)))
        st['price'] = (self._median_table(area_key, y, self.min_area_homes),
                       self._median_table(city_key, y, self.min_area_homes),
                       float(np.median(y)))
        return st

    # ---- building the features ----

    def _hier(self, tables, area_key, city_key):
        """accepts tables, an (area table, city table, overall number) tuple from st['ppsf'] or st['price'],
        and each row's area and city keys.

        returns each row's area value, falling back to its city's value if the area isn't in the
        table, then to the overall number.
        """
        area_t, city_t, overall = tables
        # inner lookup: city value, or overall if city missing. outer: area value, or that if area missing
        return self._lookup(area_t, area_key, self._lookup(city_t, city_key, overall))

    def _apply(self, X, st):
        """accepts rows X and st, the dict from _stats.

        returns X with new columns:
        land, building and aux rates and $ estimates (rate x lot, rate x effective sqft, rate x aux area),
        FORMULA_EST = land + building + aux, and its log,
        AREA_PPSF (typical $ per living sqft), V3_EST = AREA_PPSF x living sqft, and its log,
        FORMULA_OFFSET = log formula estimate clipped to within band of log V3_EST (the start point for lgb_resid),
        OFFSET_BANDED = 1 if that clip changed the value.
        """
        lot, eff_sf, aux, living = self._inputs(X, st['lot_fill'])
        area_key, city_key, bc_key = self._keys(X)
        glob = st['global']

        out = pd.DataFrame(index=X.index) # same index as X, so the concat lines up

        # land: base + rate x lot, from the home's area (global rate if area unseen)
        out['LAND_BASE'] = self._lookup(st['land_base'], area_key, glob['land_base'])
        out['LAND_RATE'] = self._lookup(st['land_rate'], area_key, glob['land_rate'])
        out['LAND_VALUE_EST'] = out['LAND_BASE'] + out['LAND_RATE'] * lot
        # building: rate x effective sqft, from the home's building class x MAP_INFO_1
        out['BLDG_RATE'] = self._lookup(st['bldg_rate'], bc_key, glob['bldg_rate'])
        out['BLDG_VALUE_EST'] = out['BLDG_RATE'] * eff_sf
        # aux: one rate for everyone x aux area
        out['AUX_RATE'] = st['aux_rate']
        out['AUX_VALUE_EST'] = st['aux_rate'] * aux
        # total formula estimate, plus its log (clipped first so log1p never sees a negative)
        out['FORMULA_EST'] = out['LAND_VALUE_EST'] + out['BLDG_VALUE_EST'] + out['AUX_VALUE_EST']
        out['LOG_FORMULA_EST'] = np.log1p(out['FORMULA_EST'].clip(*self.price_clip))

        # simpler estimate: typical $ per living sqft x living sqft (area -> city -> everyone)
        out['AREA_PPSF'] = self._hier(st['ppsf'], area_key, city_key)
        typical_price = self._hier(st['price'], area_key, city_key)
        out['V3_EST'] = np.where(living > 0, out['AREA_PPSF'] * living, typical_price) # no living area -> typical price
        out['LOG_V3_EST'] = np.log1p(out['V3_EST'].clip(*self.price_clip))

        # starting point for lgb_resid: formula estimate, but kept within band (~2x) of the simple estimate
        lo, hi = out['LOG_V3_EST'] - self.band, out['LOG_V3_EST'] + self.band
        out['FORMULA_OFFSET'] = out['LOG_FORMULA_EST'].clip(lo, hi)
        out['OFFSET_BANDED'] = ((out['LOG_FORMULA_EST'] < lo) | (out['LOG_FORMULA_EST'] > hi)).astype(float) # 1 if clipped
        return pd.concat([X, out], axis=1) # original columns + new ones
