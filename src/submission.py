import pandas as pd
import numpy as np
import category_encoders as ce
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import RidgeCV
import lightgbm as lgb
import xgboost as xgb
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import StackingRegressor
import joblib
import sklearn
from paths import PREPROCESSED, PREPROCESSED_EXTRA, MODEL, JOBLIB_DIR, SUBMISSION_DIR

sklearn.set_config(transform_output="pandas")

X_train, X_test, y_train, y_test, df, df_imp_agg = joblib.load(PREPROCESSED)

import sys
# optional arguments: a model file name inside joblib/ and an output file name inside submissions/
#   python src/submission.py model_fixed_trees.joblib fixed_trees_submission.csv
MODEL_FILE = (JOBLIB_DIR / sys.argv[1]) if len(sys.argv) > 1 else MODEL
OUT_FILE = (SUBMISSION_DIR / sys.argv[2]) if len(sys.argv) > 2 else (SUBMISSION_DIR / "final_submission.csv")
model = joblib.load(MODEL_FILE)






### UNLABELED FOR SUBMISSION

X_unlabeled, dup_groups = joblib.load(PREPROCESSED_EXTRA)

X_unlabeled = X_unlabeled[X_train.columns] # recheck column order

final_predictions = np.clip(model.predict(X_unlabeled), 0, None)

submission = pd.DataFrame({
    'KAGGLE_ID': X_unlabeled.index, # KAGGLE_ID must be included
    'Y': final_predictions # Y is the predicted target
})

submission.to_csv(OUT_FILE, index=False)
print(f"wrote {OUT_FILE} from {MODEL_FILE}")

