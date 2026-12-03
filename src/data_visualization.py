import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from paths import PREPROCESSED, EDA_FIGURES_DIR

X_train, X_test, y_train, y_test, df, df_imp_agg = joblib.load(PREPROCESSED)

# area size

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
