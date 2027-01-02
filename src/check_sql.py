"""
CHECKS THAT THE SQL FEATURES MATCH THE PANDAS FEATURES

Builds both and compares them column by column. Saves nothing. Run it after changing features_pandas.py or sql/:
    python src/check_sql.py

AUX_MAIN_WALL is expected to differ for some homes: when a property's largest structures are the same size, the
pandas version picks one arbitrarily and the SQL version picks the first alphabetically.
"""

import sys
import numpy as np
import pandas as pd
import features_pandas
import features_sql

EXPECTED = {'AUX_MAIN_WALL'}
TOLERANCE = 1e-9 # relative; allows for rounding in the last digits


def count_differences(a, b):
    """Number of rows where two columns differ. Missing values match each other."""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        if a.dtype.kind in 'iub' and b.dtype.kind in 'iub': # whole numbers and True/False: exact
            return int((a.to_numpy() != b.to_numpy()).sum())
        return int((~np.isclose(a.to_numpy(float), b.to_numpy(float), rtol=TOLERANCE, atol=TOLERANCE, equal_nan=True)).sum())
    return int((a.astype(object).where(a.notna(), None) != b.astype(object).where(b.notna(), None)).sum())


df_pandas, _ = features_pandas.build_features()
df_sql, _ = features_sql.build_features()
problems = []

if not df_pandas.index.equals(df_sql.index):
    sys.exit(f"The homes or their order differ: pandas {len(df_pandas):,} rows, SQL {len(df_sql):,} rows.")

for col in df_pandas.columns.symmetric_difference(df_sql.columns):
    problems.append(f"{col}: only in the {'pandas' if col in df_pandas else 'SQL'} version")

shared = [c for c in df_pandas.columns if c in df_sql.columns]
if shared != [c for c in df_sql.columns if c in df_pandas.columns]:
    problems.append("the columns are in a different order")

for col in shared:
    if df_pandas[col].dtype != df_sql[col].dtype:
        problems.append(f"{col}: type is {df_pandas[col].dtype} in pandas, {df_sql[col].dtype} in SQL")
    n = count_differences(df_pandas[col], df_sql[col])
    if n and col in EXPECTED:
        print(f"expected: {col} differs for {n:,} homes ({n / len(df_sql):.2%})")
    elif n:
        problems.append(f"{col}: {n:,} homes differ")

print(f"compared {len(shared)} columns for {len(df_sql):,} homes")
if problems:
    sys.exit("DIFFERENT\n  " + "\n  ".join(problems))
print("MATCH")
