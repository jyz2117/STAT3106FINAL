"""
REFIT THE FINAL PIPELINE ON ALL LABELED DATA (train + held-out test) FOR THE KAGGLE SUBMISSION

training_validation.py fits on the 80% training split, and its CV / holdout scores describe that model.
This script refits the SAME pipeline (same models, same hyperparameters) on all 400k labeled rows, so the
submission also learns from the 20% that was held out (including its share of the expensive homes).

The pipeline is not rebuilt by hand: the saved 80% model is cloned (sklearn.clone gives an unfitted copy
with identical settings), so the two models can never drift apart.

Do NOT evaluate this model on X_test: it has seen those rows, so the score would mean nothing.

Order to run:
    python src/preprocessing.py         (must save duplicate groups for ALL labeled rows)
    python src/training_validation.py   (writes MODEL, the 80% model used for reporting)
    python src/refit_full.py            (writes MODEL_FULL and submissions/full_final_submission.csv)
"""

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

import helpers  # noqa: F401  custom classes (NeighborhoodEncoder, KeepOOF, ...) must be importable to load MODEL
from paths import PREPROCESSED, PREPROCESSED_EXTRA, MODEL, MODEL_FULL, SUBMISSION_DIR

sklearn.set_config(transform_output="pandas")


            ### LOAD DATA

X_train, X_test, y_train, y_test, df, df_imp_agg = joblib.load(PREPROCESSED)
X_unlabeled, dup_groups = joblib.load(PREPROCESSED_EXTRA)

X_full = pd.concat([X_train, X_test])
y_full = pd.concat([y_train, y_test])  # log1p(Y), same as y_train

missing = X_full.index.difference(dup_groups.index)
if len(missing):
    raise RuntimeError(
        f"{len(missing):,} labeled rows have no duplicate group. preprocessing_extra.joblib was saved by an "
        "older preprocessing.py that kept groups for the training rows only: re-run src/preprocessing.py.")
groups_full = dup_groups.loc[X_full.index]


            ### FOLDS FOR THE STACKING META-LEARNER

# same scheme as training_validation.py, rebuilt for all rows: identical homes stay in the same fold
full_splits = list(GroupKFold(n_splits=5, shuffle=True, random_state=42).split(X_full, groups=groups_full))


            ### CLONE THE 80% PIPELINE AND REFIT

full_model = clone(joblib.load(MODEL))               # unfitted copy, same models and hyperparameters
full_model.set_params(ensemble__cv=full_splits)      # old folds only cover the 80% rows
full_model.fit(X_full, np.expm1(y_full))             # fit on dollars, as in training_validation.py

joblib.dump(full_model, MODEL_FULL)
print(f"refit on {len(X_full):,} rows ({len(X_train):,} train + {len(X_test):,} held-out); wrote {MODEL_FULL}")


            ### KAGGLE SUBMISSION FROM THE FULL-DATA MODEL

# same steps as submission.py, using the model just fitted
X_kaggle = X_unlabeled[X_train.columns]                          # same columns, same order as training
final_predictions = np.clip(full_model.predict(X_kaggle), 0, None)  # prices can't be negative

submission = pd.DataFrame({
    'KAGGLE_ID': X_kaggle.index,  # KAGGLE_ID must be included
    'Y': final_predictions,       # predicted price in dollars
})

out_file = SUBMISSION_DIR / "full_final_submission.csv"
submission.to_csv(out_file, index=False)
print(f"wrote {out_file} ({len(submission):,} rows)")
