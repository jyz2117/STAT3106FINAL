"""
LOADS DATA AND AUXILIARY DATA, CLEANS THEM, AND BUILDS EVERY FEATURE (PANDAS VERSION)

preprocessing.py runs this 

"""

import pandas as pd
import numpy as np
from paths import DATA_DIR


def build_features():
    """Returns (df, df_imp_agg), both indexed by KAGGLE_ID.

    df:          one row per home, labeled then unlabeled, in the order of the Kaggle files
    df_imp_agg:  one row per property in the improvements file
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

    COUNT_AS_AREA_TYPES = ['POOL', 'SPA', 'TENNIS COURT']
    count_as_area = df_imp['IMPR_TYP_DESC'].str.strip().str.upper().isin(COUNT_AS_AREA_TYPES)
    df_imp.loc[count_as_area, 'AREA_SIZE'] = 0


                ### IMPLAUSIBLE IMPROVEMENT AREAS (TOO SMALL OR TOO BIG)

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

    return df, df_imp_agg
