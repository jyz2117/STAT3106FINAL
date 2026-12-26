import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from paths import PREPROCESSED, EDA_FIGURES_DIR

X_train, X_test, y_train, y_test, df, df_imp_agg = joblib.load(PREPROCESSED)

# area size

df = pd.read_csv(DATA_DIR / "fall_2026_training.csv", index_col=0, engine='pyarrow')
df['LOG_Y'] = np.log1p(df['Y']) # Y is skewed


threshold = 200

filtered_df = df[df["AREA_SIZE"] < threshold]
filtered_df.plot(x="LOG_Y", y="AREA_SIZE", kind="scatter")
plt.show()




## correlation matrix

df = df.select_dtypes(include='number')
correlation_matrix = df.corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=False, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix Heatmap")
plt.show()



### CHECK FOR MISINPUTED VAIRABLES, E.G. ACT AGE

df['YR_DIFF'] = df['YR_BUILT'] - df['EFF_YR_BUILT']

plt.scatter(df['LOG_Y'], df['YR_DIFF'])

plt.title("YR_DIFF vs LOG_Y")
plt.xlabel("LOG_Y")
plt.ylabel("YR_DIFF")
plt.savefig(EDA_FIGURES_DIR / "yr_diff_vsY.png")
plt.show()


## lots of misinputed values for both of these

plt.scatter(df['YR_BUILT'], df['EFF_YR_BUILT'])

plt.title("YR_BUILT vs EFF_YR_BUILT")
plt.xlabel("YR_BUILT")
plt.ylabel("EFF_YR_BUILT")
plt.savefig(EDA_FIGURES_DIR / "yr_diff.png")
plt.show()

## lots of misinputed values for both of these

plt.scatter(df['ACT_AGE'], df['EFF_YR_BUILT'])

plt.title("ACT_AGE vs EFF_YR_BUILT")
plt.xlabel("ACT_AGE")
plt.ylabel("EFF_YR_BUILT")
plt.savefig(EDA_FIGURES_DIR / "ACT_AGE_vs_YR.png")
plt.show()



plt.scatter(df['TOT_LIVING_AREA_SF'], df['TOT_MAIN_SF'])

plt.title("TOT_MAIN vs TOT_LIVING_AREA")
plt.xlabel("TOT_LIVING_AREA")
plt.ylabel("TOT_MAIN")
plt.savefig(EDA_FIGURES_DIR / "tot_sf.png")
plt.show()

feat_vs_target = ['YR_BUILT', 'EFF_YR_BUILT', 'ACT_AGE', 'CDU_SCORE', 'DEPRECIATION_PCT', 'TOT_LIVING_AREA_SF', 'AREA_SIZE', 'NUM_BEDROOMS']

for feat in feat_vs_target:
    plt.scatter(df[feat], df['LOG_Y'])

    plt.title(f"{feat} vs LOG_Y")
    plt.xlabel(feat)
    plt.ylabel("LOG_Y")
    plt.savefig(EDA_FIGURES_DIR / f"{feat}.png")



import sklearn
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import helpers  
from paths import DATA_DIR, MODEL, PREPROCESSED_EXTRA, RESULTS_DIR, REPORT_FIGURES_DIR

sklearn.set_config(transform_output="pandas")

BLUE, ORANGE, LIGHT_BLUE = '#257de0', '#f47230', '#9dc8f7'   # palette slots 1 and 2, and a light blue step
INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
BLUES = LinearSegmentedColormap.from_list('blues', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])

plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 14, 'axes.titlecolor': INK, 'axes.labelsize': 12,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK_2, 'xtick.color': INK_2, 'ytick.color': INK_2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'legend.frameon': False, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})


def save(fig, name):
    """saves fig to figures/report/name, then shows it"""
    fig.savefig(REPORT_FIGURES_DIR / name)
    print(f"saved {REPORT_FIGURES_DIR / name}")
    plt.show()


def cached(path, compute):
    """returns the table at path, or computes and saves it if it's missing or older than the model"""
    if path.exists() and path.stat().st_mtime > MODEL.stat().st_mtime:
        index_name = pd.read_csv(path, nrows=0).columns[0]
        return pd.read_csv(path, dtype={index_name: str}).set_index(index_name)  # str keeps leading zeros in ids
    out = compute()
    out.to_csv(path)
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2)))


def dollars(v, _=None):
    """axis formatter: 1500000 -> $1.5M, 250000 -> $250K"""
    if v == 0:
        return "$0"
    return f"${v / 1e6:,.0f}M" if abs(v) >= 1e6 else f"${v / 1e3:,.0f}K"


            ### SHARED INPUTS

model = joblib.load(MODEL)
ensemble = model.named_steps['ensemble']
meta = ensemble.final_estimator_ 
names = [n.upper() for n in ensemble.named_estimators_]
_, dup_groups = joblib.load(PREPROCESSED_EXTRA)
train_groups = dup_groups.loc[X_train.index]

y_test_dollars = np.expm1(y_test)
holdout = cached(RESULTS_DIR / "holdout_predictions.csv", lambda: pd.DataFrame(
    {'actual': y_test_dollars, 'predicted': np.clip(model.predict(X_test), 0, None)}, index=X_test.index))

raw = pd.read_csv(DATA_DIR / "fall_2026_training.csv", index_col=0, engine='pyarrow').drop(columns=['HOSPITALS', 'JNR_COLLEGE'])



            ### 2. CORRELATION OF BASE-MODEL ERRORS

errors = pd.DataFrame(meta.oof_, columns=names).sub(meta.y_, axis=0)
corr = errors.corr()
fig, ax = plt.subplots(figsize=(1.3 * len(names) + 2, 1.1 * len(names) + 1))
sns.heatmap(corr, annot=True, fmt=".2f", cmap=BLUES, vmin=min(0, corr.min().min()), vmax=1, square=True,
            linewidths=2, linecolor='white', cbar_kws={'label': 'Correlation of errors', 'shrink': 0.8}, ax=ax)
ax.grid(False)
ax.tick_params(length=0)
ax.set_title("Correlation of base models' out-of-fold errors ($)", loc='left')
save(fig, "error_correlation.png")


            ### 3. FEATURE IMPORTANCE: SHUFFLING FEATURE GROUPS ON THE HOLDOUT

LIVING_COLS = {'TOT_MAIN_SF', 'TOT_LIVING_AREA_SF', 'LOG_LIVING', 'EFFECTIVE_SF', 'LOG_EFFECTIVE_SF', 'EFFECTIVE_TOTAL_SF',
               'LOG_EFFECTIVE_TOTAL_SF', 'TOTAL_USABLE_SPACE', 'SF_PER_UNIT', 'NUM_UNITS', 'NUM_STORIES_DESC'}
AMENITY_COLS = {'BATHS_PER_BED', 'SPRINKLER_SYS', 'DECK', 'SPA', 'POOL', 'SAUNA', 'AMENITY_COUNT'}

def feature_group(col):
    if col in ('CITY', 'MAP_INFO_1', 'MAP_INFO_2', 'SCHOOLS', 'ZONING', 'SPECIAL_DIST') or col.startswith('NBX_'):
        return 'Location'
    if col.endswith('_VS_NBHD'):
        return 'Size and age vs. neighborhood'
    if col == 'BLDG_CLASS_CODE':
        return 'Building class'
    if col in LIVING_COLS:
        return 'Living area'
    if col in ('AREA_SIZE', 'LOG_LOT', 'LOT_TO_BLDG', 'LOT_MISSING', 'LOT_IN_ACRES'):
        return 'Lot size'
    if col in ('YR_BUILT', 'EFF_YR_BUILT', 'ACT_AGE', 'REMODEL_GAP'):
        return 'Age'
    if col in ('CDU_SCORE', 'DEPRECIATION_PCT', 'PCT_COMPLETE', 'INCOMPLETE'):
        return 'Condition'
    if col.startswith('AUX_') or col in ('TOTAL_AUX_AREA', 'EFFECTIVE_AUX_AREA', 'TOTAL_AUX_STORIES', 'MAX_AUX_DEPR'):
        return 'Improvements file'
    if col.startswith('NUM_') or col in AMENITY_COLS:
        return 'Rooms and amenities'
    if col.endswith('_DESC'):
        return 'Construction'
    if col == 'DUP_COUNT':
        return 'Duplicate count'
    raise ValueError(f"no feature group for {col}")

def group_permutation_importance(seed=42):
    groups = pd.Series({c: feature_group(c) for c in X_test.columns})
    baseline = rmse(holdout['actual'], holdout['predicted'])
    order = np.random.default_rng(seed).permutation(len(X_test))
    rows = []
    for group, cols in groups.groupby(groups).groups.items():
        X_shuffled = X_test.copy()
        for c in cols:  # column by column keeps each column's dtype
            X_shuffled[c] = X_test[c].iloc[order].set_axis(X_test.index)
        increase = rmse(holdout['actual'], np.clip(model.predict(X_shuffled), 0, None)) - baseline
        rows.append({'group': group, 'n_features': len(cols), 'rmse_increase': increase})
        print(f"  {group:<30} +${increase:,.0f}")
    return pd.DataFrame(rows).set_index('group')

importance = cached(RESULTS_DIR / "feature_group_importance.csv", group_permutation_importance)
importance = importance.sort_values('rmse_increase')
fig, ax = plt.subplots(figsize=(10, 0.45 * len(importance) + 1.5))
labels = [f"{g} ({n})" for g, n in zip(importance.index, importance['n_features'])]
bars = ax.barh(labels, importance['rmse_increase'], color=BLUE, height=0.65)
ax.bar_label(bars, labels=[f"+${v:,.0f}" for v in importance['rmse_increase']], padding=6, color=INK)
ax.xaxis.set_major_formatter(FuncFormatter(dollars))
ax.grid(axis='y', visible=False)
ax.set_xlabel("Changed in RMSE when permutated")
ax.set_title("Permutation Importance in Feat groups", loc='left')
save(fig, "feature_group_importance.png")


            ### 4. LOT SIZES RECORDED IN ACRES

lot = raw['AREA_SIZE']
small = raw.loc[(lot > 0) & (lot <= 50), ['AREA_SIZE', 'Y']]
in_acres = small['AREA_SIZE'] < 20
fig, (before, after) = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

before.scatter(small.loc[~in_acres, 'AREA_SIZE'], np.log1p(small.loc[~in_acres, 'Y']), s=10, lw=0, alpha=0.6,
               color=INK_2, label=f"Areas inputted in sqft: ({(~in_acres).sum():,})")
before.scatter(small.loc[in_acres, 'AREA_SIZE'], np.log1p(small.loc[in_acres, 'Y']), s=10, lw=0, alpha=0.4,
               color=ORANGE, label=f"Areas inputted in Acres: ({in_acres.sum():,})")
before.axvline(20, color=INK, ls='--', lw=1)
before.set_xlabel("raw, original, area")
before.set_ylabel("log(1 + price)")
before.set_title("RAW AREA DATA", loc='left')
for handle in before.legend(loc='lower right', markerscale=2, frameon=True, facecolor='white', edgecolor='none',
                            framealpha=1).legend_handles:  # white box hides the cutoff line behind the text
    handle.set_alpha(1)

normal = raw.loc[lot >= 20, ['AREA_SIZE', 'Y']].sample(20_000, random_state=42)
after.scatter(normal['AREA_SIZE'], np.log1p(normal['Y']), s=6, lw=0, alpha=0.25, color=INK_2,
              label="Homes kept in sqft")
after.scatter(small.loc[in_acres, 'AREA_SIZE'] * 43_560, np.log1p(small.loc[in_acres, 'Y']), s=10, lw=0, alpha=0.4,
              color=ORANGE, label="Areas converted from acres to sqft")
after.set_xscale('log')
after.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
after.set_xlabel("Lot size in sq ft (log scale)")
after.set_title("After conversion for areas < 20", loc='left')
for handle in after.legend(loc='lower right', markerscale=2).legend_handles:
    handle.set_alpha(1)
save(fig, "lot_acres_fix.png")


            ### 5. IMPROVEMENTS PLACEHOLDER YEARS

imp_year = pd.read_csv(DATA_DIR / "fall_2026_additional_improvements.csv", usecols=['YR_BUILT'])['YR_BUILT']
year_counts = pd.Series({
    '1000 (placeholder)': (imp_year == 1000).sum(),
    '9999 (placeholder)': (imp_year == 9999).sum(),
    'Real year (1800 to 2030)': imp_year.between(1800, 2030).sum(),
})  # leaves out the one row with year 0

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(year_counts.index, year_counts.values, width=0.6, color=[ORANGE, ORANGE, BLUE])
ax.bar_label(bars, labels=[f"{v:,} ({v / len(imp_year):.1%})" for v in year_counts.values], padding=4, color=INK)
ax.set_ylim(0, year_counts.max() * 1.12)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}K" if v else "0"))
ax.grid(axis='x', visible=False)
ax.set_xlabel("YR_BUILT in the improvements file")
ax.set_ylabel(f"Rows (of {len(imp_year):,})")
ax.set_title("Improvements placeholder years", loc='left')
save(fig, "improvements_placeholder_years.png")


            ### 6. PREDICTED VS ACTUAL ON THE HOLDOUT (log scale and dollars)

actual, predicted = holdout['actual'].to_numpy(), holdout['predicted'].to_numpy()
log_actual, log_pred = np.log1p(actual), np.log1p(predicted)
sq_err = (predicted - actual) ** 2
worst = np.argsort(sq_err)[::-1][:3]

fig, (log_ax, raw_ax) = plt.subplots(1, 2, figsize=(13, 6))
lo, hi = min(log_actual.min(), log_pred.min()), max(log_actual.max(), log_pred.max())
hb = log_ax.hexbin(log_actual, log_pred, gridsize=90, bins='log', mincnt=1, cmap=BLUES, linewidths=0)
log_ax.plot([lo, hi], [lo, hi], color=INK, ls='--', lw=1)
log_ax.set_xlim(lo, hi)
log_ax.set_ylim(lo, hi)
log_ax.set_aspect('equal')
log_ax.set_xlabel("Actual log(1 + price)")
log_ax.set_ylabel("Predicted log(1 + price)")
log_ax.set_title(f"Log scale: RMSE {rmse(log_actual, log_pred):.4f}", loc='left')
fig.colorbar(hb, ax=log_ax, shrink=0.8, label='Homes per cell')

top = max(actual.max(), predicted.max()) * 1.05
raw_ax.scatter(actual, predicted, s=8, lw=0, alpha=0.35, color=BLUE)
raw_ax.scatter(actual[worst], predicted[worst], s=300, facecolors='none', edgecolors=ORANGE, linewidths=2, zorder=3)
raw_ax.plot([0, top], [0, top], color=INK, ls='--', lw=1)
raw_ax.set_xlim(0, top)
raw_ax.set_ylim(0, top)
raw_ax.set_aspect('equal')
raw_ax.xaxis.set_major_formatter(FuncFormatter(dollars))
raw_ax.yaxis.set_major_formatter(FuncFormatter(dollars))
raw_ax.set_xlabel("Actual price")
raw_ax.set_ylabel("Predicted price")
raw_ax.set_title(f"Raw dollars: RMSE ${rmse(actual, predicted):,.0f}\n"
                 f"3 worst homes", loc='left')
fig.suptitle(f"Predicted vs. actual on the holdout", x=0.06, ha='left', fontsize=15, color=INK)
fig.tight_layout()
save(fig, "predicted_vs_actual_holdout.png")


            ### 7. HOW MUCH EACH BASE MODEL MATTERS

oof, y_oof = meta.oof_, meta.y_
ref_names = {names[i] for i in meta.model.ref_cols}   # models whose average picks the top-2% segment

def nested_cv_rmse(cols, seeds=range(5)):
    kept = [names[i] for i in cols]
    learner = clone(meta.model).set_params(ref_cols=[k for k, n in enumerate(kept) if n in ref_names] or [0])
    scores = []
    for seed in seeds:
        pred = np.empty(len(y_oof))
        for tr, va in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(oof, groups=train_groups):
            pred[va] = clone(learner).fit(oof[tr][:, cols], y_oof[tr]).predict(oof[va][:, cols])
        scores.append(rmse(y_oof, pred))
    return np.array(scores)

rng = np.random.default_rng(42)
baseline_in_sample = rmse(y_oof, meta.predict(oof))
all_models = nested_cv_rmse(list(range(len(names))))
rows = []
for j, name in enumerate(names):
    shuffled = []
    for _ in range(10):
        X_shuffled = oof.copy()
        X_shuffled[:, j] = rng.permutation(X_shuffled[:, j])
        shuffled.append(rmse(y_oof, meta.predict(X_shuffled)) - baseline_in_sample)
    dropped = nested_cv_rmse([i for i in range(len(names)) if i != j]) - all_models  # paired by seed
    rows.append({'model': name, 'shuffle': np.mean(shuffled), 'shuffle_sd': np.std(shuffled),
                 'drop': dropped.mean(), 'drop_sd': dropped.std()})
base_importance = pd.DataFrame(rows).set_index('model').sort_values('drop')

fig, (shuffle_ax, drop_ax) = plt.subplots(1, 2, figsize=(14, 0.55 * len(names) + 2.2), sharey=True)
for ax, col, title in [(shuffle_ax, 'shuffle', "Permutating base learner predictions"),
                       (drop_ax, 'drop', "Remove and refit")]:
    vals = base_importance[col]
    bars = ax.barh(base_importance.index, vals, xerr=base_importance[f'{col}_sd'], height=0.65,
                   color=[BLUE if v >= 0 else ORANGE for v in vals],
                   error_kw={'ecolor': INK_2, 'elinewidth': 1, 'capsize': 2})
    ax.bar_label(bars, labels=[f"{'+' if v >= 0 else '−'}${abs(v):,.0f}" for v in vals], padding=6, color=INK)
    ax.axvline(0, color=AXIS, lw=1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis='y', visible=False)
    ax.set_xlabel("Change in RMSE ($)")
    ax.set_title(title, loc='left')
    lo_x, hi_x = min(0, vals.min()), max(0, vals.max())
    span = hi_x - lo_x
    ax.set_xlim(lo_x - (0.25 * span if lo_x < 0 else 0.02 * span), hi_x + 0.3 * span)  # room for labels
fig.suptitle(f"Base learner importance",
             x=0.06, ha='left', fontsize=15, color=INK)

fig.tight_layout()
save(fig, "base_model_importance.png")


            ### 8. HOLDOUT ERROR BY LOCATION AND INCOME LEVEL

            # checked by hand: data_all_unblinded.csv = the training + Kaggle test rows, plus Y for the test rows and
            # one new column, ACCOUNT_NUM. It has no income column, and CITY, SCHOOLS, SPECIAL_DIST, MAP_INFO_1 and
            # MAP_INFO_2 are the same hashed codes as in the training file (only ZONING is readable), so the location
            # groups below are labeled with their codes. HOSPITALS and JNR_COLLEGE have one value each, so they are left out.

LOCATION_COLS = ['CITY', 'SCHOOLS', 'ZONING', 'SPECIAL_DIST', 'MAP_INFO_1', 'MAP_INFO_2']
MIN_HOMES = 30  # groups with fewer holdout homes are too noisy to rank
TOP_N = 5

unblinded = pd.read_csv(DATA_DIR / "data_all_unblinded.csv", index_col='KAGGLE_ID', engine='pyarrow',
                        usecols=['KAGGLE_ID', 'Y'] + LOCATION_COLS)
by_home = holdout.join(unblinded[LOCATION_COLS])
by_home['error'] = by_home['predicted'] - by_home['actual']  # above 0 = predicted too high
by_home['pct_off'] = by_home['error'].abs() / by_home['actual']

def error_by_group(col):
    """one row per group in col: how far, and in which direction, predictions are from the actual prices"""
    groups = by_home.groupby(col, observed=True)
    table = groups['error'].agg(homes='size', share_above=lambda e: (e > 0).mean(), mean_error='mean', sd_error='std',
                                rmse=lambda e: np.sqrt((e ** 2).mean()))
    return table.assign(median_pct_off=groups['pct_off'].median())

def exact_dollars(v, _=None):
    """like dollars(), but not rounded to the nearest K or M: -555 -> −$555"""
    return f"{'−' if v < 0 else ''}${abs(v):,.0f}"

def percent(v, _=None):
    return f"{v:.1%}"

def plot_group_error(table, title, name):
    """one row of bars per group: mean error, SD of the error, and typical percent error"""
    print(f"\n{title}\n{table.round(3).to_string()}")
    labels = [f"{g}\n{n:,} homes, {above:.0%} predicted too high".replace('$', r'\$')  # \$ = a plain dollar sign, not math text
              for g, n, above in zip(table.index, table['homes'], table['share_above'])]
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.75 * len(table) + 1.8), sharey=True)
    for ax, col, panel, fmt in [(axes[0], 'mean_error', "Mean error (predicted − actual)", exact_dollars),
                                (axes[1], 'sd_error', "SD of error", exact_dollars),
                                (axes[2], 'median_pct_off', "Median % off, either direction", percent)]:
        vals = table[col]
        bars = ax.barh(labels, vals, height=0.6, color=[BLUE if v >= 0 else ORANGE for v in vals])
        ax.bar_label(bars, labels=[fmt(v) for v in vals], padding=6, color=INK)
        ax.axvline(0, color=AXIS, lw=1)
        ax.margins(x=0.5)  # room for labels
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.xaxis.set_major_formatter(FuncFormatter(fmt))
        ax.grid(axis='y', visible=False)
        ax.set_title(panel, loc='left', fontsize=12)
    axes[0].invert_yaxis()  # first row of the table on top
    fig.suptitle(title, x=0.01, ha='left', fontsize=15, color=INK)
    fig.tight_layout()
    save(fig, name)

# location: the groups with the largest RMSE
for col in LOCATION_COLS:
    table = error_by_group(col)
    table = table[table['homes'] >= MIN_HOMES]
    plot_group_error(table.nlargest(TOP_N, 'rmse'), name=f"error_by_{col.lower()}.png",
                     title=f"{col}: {TOP_N} largest RMSEs of the {len(table):,} groups with {MIN_HOMES}+ holdout homes")

# income level: not in the data, so it is approximated by the median home value of the home's neighborhood (MAP_INFO_2),
# cut into five equal-sized levels. Holdout homes are left out of the medians so no home's own price sets its level.
INCOME_LEVELS = ['Low', 'Lower-middle', 'Middle', 'Upper-middle', 'High']
nbhd_value = unblinded.drop(index=holdout.index).groupby('MAP_INFO_2')['Y'].median()
by_home['INCOME_LEVEL'], edges = pd.qcut(by_home['MAP_INFO_2'].map(nbhd_value), len(INCOME_LEVELS), labels=INCOME_LEVELS,
                                         retbins=True)
income = error_by_group('INCOME_LEVEL')
income.index = [f"{level} ({dollars(lo)} to {dollars(hi)})" for level, lo, hi in zip(income.index, edges[:-1], edges[1:])]
plot_group_error(income, "Income level (approximated by the neighborhood's median home value)", "error_by_income_level.png")
