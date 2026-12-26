import pandas as pd
import numpy as np
import category_encoders as ce
from sklearn.model_selection import train_test_split
import joblib
import sklearn
import matplotlib.pyplot as plt
from paths import DATA_DIR, PREPROCESSED, PREPROCESSED_EXTRA


sklearn.set_config(transform_output="pandas")

"""
LOADS DATA, AUXILIARY DATA, PERFORMS BASIC FEATURE ENGINEERING, STRATIFIED TRAIN_TEST_SPLIT, AND
DROPS UNECESSARY COLUMNS

CHANGE TAGS USED IN THE COMMENTS BELOW (which problem each change addresses):
  [P2] location features          [P3] use more of the improvements file
  [P4] data cleaning              [P5] more engineered features
  [FIX] train/submission mismatch: the Kaggle test file now goes through exactly the same code as the
        training file (it used to be re-implemented, slightly differently, in submission.py)
"""


            ### READ DATA

df = pd.read_csv(DATA_DIR / "fall_2026_training.csv", index_col=0, engine='pyarrow')
df_imp = pd.read_csv(DATA_DIR / "fall_2026_additional_improvements.csv")
df = df.drop(columns=['HOSPITALS', 'JNR_COLLEGE'])

# append unlabeld with y = NaN- makes it easier to apply feature engineering and data cleaning uniformly
df_unlabeled = pd.read_csv(DATA_DIR / "fall_2026_test_X.csv", index_col=0, engine='pyarrow')
df_unlabeled = df_unlabeled.drop(columns=['HOSPITALS', 'JNR_COLLEGE'])
df['IS_KAGGLE_TEST'] = False
df_unlabeled['IS_KAGGLE_TEST'] = True
df = pd.concat([df, df_unlabeled])


            ### DUPLICATE SAMPLES

            # 9232 rows had identical features, likely units in the same lot. 
            # These were grouped and flagged, with columns ‘DUP_GROUP’ AND ‘DUP_COUNT’, 
            # in order to have a feature that could be used to downweight these samples 
            # (considering they come from the same lot, I don’t want them to 
            # overinfluence training). They were grouped so that when running any CV, 
            # any given group would be included in the same fold to avoid leakage (a 
            # model could cheat by predicting on the ‘same’ property.) 

raw_feature_cols = [c for c in df.columns if c not in ('Y', 'IS_KAGGLE_TEST')]
df['DUP_GROUP'] = pd.util.hash_pandas_object(df[raw_feature_cols], index=False).to_numpy()
df['DUP_COUNT'] = df.groupby('DUP_GROUP')['DUP_GROUP'].transform('size')


            ### NEGATIVE AND MISSING AREA VALUES

# basic data cleanup
df['AREA_SIZE'] = df['AREA_SIZE'].where(df['AREA_SIZE'] > 0) # many are misinputted negatively
df['LOT_MISSING'] = df['AREA_SIZE'].isna() # assign bool value to those in a separate col


            ### FIX AREA UNITS

SQFT_PER_ACRE = 43560
ACRE_CUTOFF = 20
df['LOT_IN_ACRES'] = df['AREA_SIZE'] < ACRE_CUTOFF # missing lots compare False, BOOL COLUMN
df.loc[df['LOT_IN_ACRES'], 'AREA_SIZE'] = df.loc[df['LOT_IN_ACRES'], 'AREA_SIZE'] * SQFT_PER_ACRE


            ### MISINPUTTED AGE/YEAR VALUES

for col in ['YR_BUILT', 'EFF_YR_BUILT']: # some are also misinputted, set to 1800
    df[col] = df[col].where(df[col] >= 1800)
df['ACT_AGE'] = df['ACT_AGE'].where(df['ACT_AGE'] <= 300) # age cannot be more than 300


            ### POOL / SPA / TENNIS COURT AREAS ARE COUNTS, NOT SQ FT

# [AREA-COUNT] ADDED: for pools, spas and tennis courts the improvements file's AREA_SIZE is a COUNT, not square
# feet: 92% of pool rows, 93% of spa rows and 78% of tennis-court rows are <= 5 (half are exactly 1), and the rest
# are unreliable (pool "areas" up to 300,001 sq ft). Pools alone were 13% of all improvement area, so these values
# were distorting TOTAL_AUX_AREA, EFFECTIVE_AUX_AREA, TOTAL_USABLE_SPACE and the choice of the largest structure.
# Their area is set to 0 (they no longer count toward any area feature) and they get no AUX_AREA_<type> column;
# how many each home has is still in AUX_N_POOL / AUX_N_SPA / AUX_N_TENNIS_COURT.
COUNT_AS_AREA_TYPES = ['POOL', 'SPA', 'TENNIS COURT']
count_as_area = df_imp['IMPR_TYP_DESC'].str.strip().str.upper().isin(COUNT_AS_AREA_TYPES)
df_imp.loc[count_as_area, 'AREA_SIZE'] = 0


            ### IMPLAUSIBLE IMPROVEMENT AREAS (TOO SMALL OR TOO BIG)

# [AREA-JUNK] ADDED: for every other improvement type, two kinds of value cannot be a real size:
#   too small: 5 sq ft or less (9,911 rows, almost all 0 or 1 -- 48% of DECK rows, 13% of OUTDOOR LIVING
#              AREA, 2% of STORAGE BUILDING ...): the structure exists but its size was not recorded
#   too big:   more than twice the home's lot (lot of at least 1,000 sq ft, after the acre fix), more than 15x the
#              home's living area, or 100,000 sq ft or more. 22 rows, e.g. an attached garage of 525,000 sq ft,
#              detached living quarters of 440,000, 25,000 sq ft "outdoor living areas" on 10,000 sq ft lots.
#              (Lots under 1,000 sq ft are ignored here: those lot values are themselves unreliable.)
# Both are replaced by the median size of that improvement type (computed from the plausible rows), so the
# structure still counts toward the area totals with a typical size, instead of 0 or a junk value.
df_imp['AREA_SIZE'] = df_imp['AREA_SIZE'].astype(float)  # stored as whole numbers; the medians below may not be
home_living = df_imp['KAGGLE_ID'].map(df['TOT_LIVING_AREA_SF'].where(df['TOT_LIVING_AREA_SF'] > 0))
home_lot = df_imp['KAGGLE_ID'].map(df['AREA_SIZE'])  # sq ft after the acre fix; missing lots are NaN
imp_area = df_imp['AREA_SIZE']
too_small = imp_area <= 5
too_big = (((home_lot >= 1000) & (imp_area > 2 * home_lot))
           | (imp_area > 15 * home_living)
           | (imp_area >= 100_000))
implausible = ~count_as_area & (too_small | too_big)
type_median_area = df_imp.loc[~count_as_area & ~implausible].groupby('IMPR_TYP_DESC')['AREA_SIZE'].median()
df_imp.loc[implausible, 'AREA_SIZE'] = df_imp.loc[implausible, 'IMPR_TYP_DESC'].map(type_median_area)


            ### ASSESSOR FORMULA

df_imp['DEPR_AREA'] = df_imp['AREA_SIZE'] * (1 - df_imp['DEPRECIATION_PCT'].clip(0, 100) / 100)


            ### AGGREGATE IMPROVEMENT VALUES

df_imp_agg = df_imp.groupby('KAGGLE_ID').agg( # rows are by kaggle id, but >400k because they represent additional strucutres on the properrty
    TOTAL_AUX_AREA=('AREA_SIZE', 'sum'), # sum of areas of additional structures
    EFFECTIVE_AUX_AREA=('DEPR_AREA', 'sum'), # [ASSESSOR] sum of depreciated areas of additional structures
    AUX_COUNT=('IMPR_TYP_DESC', 'count'), # num of additional structures
    MAX_AUX_DEPR=('DEPRECIATION_PCT', 'max'), # max depreciation of additional structures
    TOTAL_AUX_STORIES=('NUM_STORIES', 'sum') # sum of areas of additional structures
)


            # area sum for kaggle_id's with the same 'IMPR_TYP_DESC' --> creates columns per type of improvement, and the sums the

def _clean(name):            # for readaibility- clean col names from feature values
    return str(name).strip().upper().replace(' ', '_')

# values for that (multiple of the same improvement on the same property)
type_area = df_imp.loc[~count_as_area].pivot_table(index='KAGGLE_ID', columns='IMPR_TYP_DESC', values='AREA_SIZE', aggfunc='sum', fill_value=0) # [AREA-COUNT] CHANGED: count-as-area types left out (their area is 0)
type_area.columns = [f'AUX_AREA_{_clean(c)}' for c in type_area.columns]
# counts of each improvement type per property
type_count = pd.crosstab(df_imp['KAGGLE_ID'], df_imp['IMPR_TYP_DESC'])
type_count.columns = [f'AUX_N_{_clean(c)}' for c in type_count.columns]
# counts of contruction type per property
constr_count = pd.crosstab(df_imp['KAGGLE_ID'], df_imp['CONSTR_TYP_DESC'])
constr_count.columns = [f'AUX_CONSTR_{_clean(c)}' for c in constr_count.columns]
# counts per floor type per property
floor_count = pd.crosstab(df_imp['KAGGLE_ID'], df_imp['FLOOR_TYP_DESC'])
floor_count.columns = [f'AUX_FLOOR_{_clean(c)}' for c in floor_count.columns]


            ### MISINPUTTED IMPROVEMENT YEAR/AGE VALUES

            # 88% of rows hold a placeholder like 1000 or 9999, so
            # group by property and the year the improvement was built,
            # then create features- the year of the latest improvement, and the amount of recent improvements
            
real_year = df_imp.loc[df_imp['YR_BUILT'].between(1800, 2030)].groupby('KAGGLE_ID')['YR_BUILT'] # exclude placeholders
year_feats = pd.DataFrame({'AUX_NEWEST_YR': real_year.max(), 'AUX_N_DATED': real_year.size()})

            # exterior wall of the largest additional structure
main_wall = df_imp.sort_values('AREA_SIZE').groupby('KAGGLE_ID')['EXT_WALL_DESC'].last().rename('AUX_MAIN_WALL')


            ### COMBINE IMPROVEMENT FEATURES AND ADD TO DF

df_imp_agg = df_imp_agg.join([type_area, type_count, constr_count, floor_count, year_feats, main_wall]) # processed df_imp
df = pd.merge(df, df_imp_agg, on='KAGGLE_ID', how='left') # combine improvements with original df


            ### NAN OR NONE FOR PROPERTIES WITHOUT IMPROVEMENTS

aux_zero_cols = [c for c in df_imp_agg.columns if c not in ('AUX_NEWEST_YR', 'AUX_MAIN_WALL')] # properties not in the improvements didn't have any, so fill with 0 and 'NONE'
df[aux_zero_cols] = df[aux_zero_cols].fillna(0)
df['AUX_MAIN_WALL'] = df['AUX_MAIN_WALL'].fillna('NONE') # clean NaN values

            ### LOG Y (FOR RIGHT SKEW)

df['LOG_Y'] = np.log1p(df['Y']) # Y is skewed

df['Y_BIN'] = pd.qcut(df['LOG_Y'], q=10, labels=False, duplicates='drop') # create strata for train test split
df['strata'] = df['SCHOOLS'] + "_" + df['ZONING'] + "_" + df['Y_BIN'].astype(str)

counts = df['strata'].value_counts() # get rare strata, create new group
df.loc[df['strata'].isin(counts[counts < 5].index), 'strata'] = 'rare'
df['strata'] = df['strata'].fillna('rare')


            ### CDU MAPPING TO NUM

cdu_mapping = { # convert strings to num
    'EXCELLENT': 8.0, 'VERY GOOD': 7.0, 'GOOD': 6.0, 'AVERAGE': 5.0,
    'FAIR': 4.0, 'POOR': 3.0, 'VERY POOR': 2.0, 'UNDESIRABLE': 1.0,
    'MANUALLY ENTER DEPRECIATION': 5.0, 'UNASSIGNED': 5.0
}
df['CDU_SCORE'] = df['CDU_RATING_DESC'].map(cdu_mapping).fillna(4).astype(float)


            ### basic feature manipulation

df['TOTAL_USABLE_SPACE'] = df['TOT_LIVING_AREA_SF'] + df['TOTAL_AUX_AREA']
df['REMODEL_GAP'] = df['EFF_YR_BUILT'] - df['YR_BUILT'] # > 0 -> renovated after it was built
df['INCOMPLETE'] = df['PCT_COMPLETE'] < 100  # still under construction
df['AMENITY_COUNT'] = df[['SPRINKLER_SYS', 'DECK', 'SPA', 'POOL', 'SAUNA']].sum(axis=1)
df['LOT_TO_BLDG'] = df['AREA_SIZE'] / df['TOT_LIVING_AREA_SF'].where(df['TOT_LIVING_AREA_SF'] > 0) # ratio of the entire lot to building area
df['SF_PER_UNIT'] = df['TOT_LIVING_AREA_SF'] / df['NUM_UNITS'].where(df['NUM_UNITS'] > 0) # self explanatory
df['BATHS_PER_BED'] = (df['NUM_FULL_BATHS'] + 0.5 * df['NUM_HALF_BATHS']) / df['NUM_BEDROOMS'].where(df['NUM_BEDROOMS'] > 0)
# assessment = land value + building value, so give the models lot size and living area on separate log scales
df['LOG_LOT'] = np.log1p(df['AREA_SIZE'])
df['LOG_LIVING'] = np.log1p(df['TOT_LIVING_AREA_SF'])


            ### ASSESSOR FORMULA FEATS
                        
            # [ASSESSOR] cost-approach features. An assessor values the building as
            #   cost per sq ft (set by quality / building class) x area x (1 - depreciation %) x share complete,
            # then adds the land. The models get each piece separately, but trees approximate products poorly,
            # so give them the product directly ("effective area"); the cost per sq ft is left to the models.

depr_share = 1 - df['DEPRECIATION_PCT'].clip(0, 100) / 100 # share of value left after depreciation
complete_share = df['PCT_COMPLETE'].clip(0, 100) / 100 # share of the building that is finished
df['EFFECTIVE_SF'] = df['TOT_LIVING_AREA_SF'] * depr_share * complete_share
df['LOG_EFFECTIVE_SF'] = np.log1p(df['EFFECTIVE_SF'])
# main building plus additional structures, each after its own depreciation
df['EFFECTIVE_TOTAL_SF'] = df['EFFECTIVE_SF'] + df['EFFECTIVE_AUX_AREA']
df['LOG_EFFECTIVE_TOTAL_SF'] = np.log1p(df['EFFECTIVE_TOTAL_SF'])


            ### NEIGHBORHOOD FEATURES, NO TARGET VARIABLE

nbhd = df.groupby('MAP_INFO_2')
df['NBX_MED_LIVING'] = nbhd['TOT_LIVING_AREA_SF'].transform('median') # avoid outliers
df['NBX_MED_AGE'] = nbhd['ACT_AGE'].transform('median')
df['NBX_MED_LOT'] = nbhd['AREA_SIZE'].transform('median')
df['NBX_MEAN_CDU'] = nbhd['CDU_SCORE'].transform('mean') # mean for score since there can't be outliers
df['NBX_HOMES'] = nbhd['TOT_LIVING_AREA_SF'].transform('size') # count of homes in map info 2 group
df['NBX_HOMES_MAP1'] = df.groupby('MAP_INFO_1')['TOT_LIVING_AREA_SF'].transform('size')

# neighborhood specific statistics
df['LIVING_VS_NBHD'] = df['TOT_LIVING_AREA_SF'] / df['NBX_MED_LIVING'].where(df['NBX_MED_LIVING'] > 0)
df['AGE_VS_NBHD'] = df['ACT_AGE'] - df['NBX_MED_AGE']
df['LOT_VS_NBHD'] = df['AREA_SIZE'] / df['NBX_MED_LOT']

# replace any divide by 0s
df = df.replace([np.inf, -np.inf], np.nan)


            ### SPLIT PUBLIC KAGGLE BACK OFF

# resplit into unlabeled and labeled
df_unlabeled = df[df['IS_KAGGLE_TEST']]
df = df[~df['IS_KAGGLE_TEST']]
dup_groups = df['DUP_GROUP']
df = df.drop(columns=['IS_KAGGLE_TEST', 'DUP_GROUP'])

X = df.drop(columns=['Y', 'LOG_Y', 'CDU_RATING_DESC', 'Y_BIN'])
y = df['LOG_Y']

            ### TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=X['strata'], random_state=42
)

# DROP STRATA
X_train = X_train.drop(columns=['strata'])
X_test = X_test.drop(columns=['strata'])

# drop the same columns as X_train
X_unlabeled = df_unlabeled[X_train.columns]


joblib.dump((X_train, X_test, y_train, y_test, df, df_imp_agg), PREPROCESSED)
# duplicate groups for every labeled row (train AND held-out test), so refit_full.py can keep
# identical homes in the same fold when it refits on all the data. Callers index it with .loc[...]
joblib.dump((X_unlabeled, dup_groups), PREPROCESSED_EXTRA)




# display
# pd.set_option('display.max_rows', None)
# pd.set_option('display.max_columns', None)
# pd.set_option("display.max_colwidth", None)
# pd.set_option("display.width", 1000)

# X_train.columns

# X_train.to_csv(DATA_DIR / 'X_train.csv', index=False)