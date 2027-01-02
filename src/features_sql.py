"""
BUILDS THE SAME FEATURES AS features_pandas.py, WITH THE SQL FILES IN sql/ (RUN BY DUCKDB)

Used by: python src/preprocessing.py --engine sql
The files run in name order (00_, 01_, ...) in a temporary in-memory database, so nothing is saved and it does
not matter whether data/housing.duckdb is open in DBeaver.
"""

import duckdb
import pandas as pd
from paths import ROOT, SQL_DIR


def build_features():
    """Returns (df, df_imp_agg), both indexed by KAGGLE_ID; see features_pandas.py."""
    con = duckdb.connect()
    con.execute(f"SET file_search_path = '{ROOT.as_posix()}'") # lets the SQL use paths like 'data/...csv'
    for path in sorted(SQL_DIR.glob("*.sql")):
        con.execute(path.read_text(encoding="utf-8"))

    df = con.execute("SELECT * EXCLUDE (row_num) FROM features ORDER BY row_num").df().set_index('KAGGLE_ID')
    df_imp_agg = con.execute("SELECT * FROM improvement_features ORDER BY KAGGLE_ID").df().set_index('KAGGLE_ID')

    # DUP_GROUP labels the identical homes that DUP_COUNT counts. It is hashed here and not in SQL because the
    # CV folds depend on the label values, and this gives the same labels (so the same folds) as the pandas version.
    raw = con.execute("SELECT * EXCLUDE (row_num, KAGGLE_ID, Y, IS_KAGGLE_TEST) FROM homes ORDER BY row_num").df()
    df.insert(df.columns.get_loc('DUP_COUNT'), 'DUP_GROUP', pd.util.hash_pandas_object(raw, index=False).to_numpy())

    con.close()
    return df, df_imp_agg
