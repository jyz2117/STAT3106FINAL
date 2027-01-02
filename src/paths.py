"""
PROJECT PATHS

Every file location the scripts read or write is defined here, as an absolute path built from this
file's location. That way the scripts behave the same whether they are run from the project root,
from src/, or line by line in the VS Code REPL (code sent to the REPL has no __file__ of its own,
but an imported module always does).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# folders
DATA_DIR = ROOT / "data"                  # raw Kaggle CSVs (not in git)
SQL_DIR = ROOT / "sql"                    # queries run by features_sql.py
JOBLIB_DIR = ROOT / "joblib"              # every .joblib that is written or loaded (not in git)
SUBMISSION_DIR = ROOT / "submissions"     # Kaggle submission files (not in git)
RESULTS_DIR = ROOT / "results"            # small result tables (tuning runs, importances)
FIGURES_DIR = ROOT / "figures"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"     # plots from data_visualization.py
REPORT_FIGURES_DIR = FIGURES_DIR / "report"  # presentation plots from data_visualization.py

# files that one script writes and other scripts read
PREPROCESSED = JOBLIB_DIR / "preprocessing.joblib"              # written by preprocessing.py
PREPROCESSED_EXTRA = JOBLIB_DIR / "preprocessing_extra.joblib"  # written by preprocessing.py
MODEL = JOBLIB_DIR / "model.joblib"                             # written by training_validation.py
MODEL_FULL = JOBLIB_DIR / "model_full.joblib"                   # written by refit_full.py

for _d in (JOBLIB_DIR, SUBMISSION_DIR, RESULTS_DIR, EDA_FIGURES_DIR, REPORT_FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)
