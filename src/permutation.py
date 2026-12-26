"""
PERMUTATION IMPORTANCE OF EACH BASE LEARNER IN THE STACK

Uses the out-of-fold base-model predictions the meta-learner was fitted on (kept by KeepOOF in
training_validation.py). For each base model, its column is shuffled and the fitted meta-learner predicts
again; the rise in RMSE (dollars) is that model's importance to the stack.

Run after training_validation.py (reads MODEL).
"""

import joblib
import numpy as np
import pandas as pd
from paths import MODEL, RESULTS_DIR

ensemble = joblib.load(MODEL).named_steps['ensemble']
meta = ensemble.final_estimator_
names = list(ensemble.named_estimators_.keys())
X, y = meta.oof_, meta.y_

def rmse(pred):
    return np.sqrt(np.mean((y - pred) ** 2))

baseline = rmse(meta.predict(X))
rng = np.random.default_rng(42)
n_repeats = 10

rows = []
for j, name in enumerate(names):
    increases = []
    for _ in range(n_repeats):
        X_perm = X.copy()
        X_perm[:, j] = rng.permutation(X_perm[:, j])
        increases.append(rmse(meta.predict(X_perm)) - baseline)
    rows.append({'model': name, 'rmse_increase': np.mean(increases), 'sd': np.std(increases)})

importance = pd.DataFrame(rows).sort_values('rmse_increase', ascending=False)
print(f"Meta-learner RMSE on out-of-fold predictions: ${baseline:,.2f}\n")
print(importance.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
importance.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
