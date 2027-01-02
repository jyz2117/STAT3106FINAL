"""
BUILDS THE FEATURES, THEN DOES THE STRATIFIED TRAIN_TEST_SPLIT AND DROPS UNECESSARY COLUMNS

The cleaning and feature engineering exist in two versions that return the same tables:
    python src/preprocessing.py                 pandas (features_pandas.py)
    python src/preprocessing.py --engine sql    SQL, run with DuckDB (features_sql.py and sql/)
Everything in this file is shared by both.
"""

import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib
from paths import PREPROCESSED, PREPROCESSED_EXTRA

parser = argparse.ArgumentParser()
parser.add_argument('--engine', choices=['pandas', 'sql'], default='pandas', help='what builds the features')
args = parser.parse_args()

if args.engine == 'sql':
    from features_sql import build_features
else:
    from features_pandas import build_features

df, df_imp_agg = build_features()


            ### LOG Y (FOR RIGHT SKEW)

df['LOG_Y'] = np.log1p(df['Y']) # Y is skewed

df['Y_BIN'] = pd.qcut(df['LOG_Y'], q=10, labels=False, duplicates='drop') # create strata for train test split
df['strata'] = df['SCHOOLS'] + "_" + df['ZONING'] + "_" + df['Y_BIN'].astype(str)

counts = df['strata'].value_counts() # get rare strata, create new group
df.loc[df['strata'].isin(counts[counts < 5].index), 'strata'] = 'rare'
df['strata'] = df['strata'].fillna('rare')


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