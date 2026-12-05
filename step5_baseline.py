"""
STEP 5 - Baseline (no optimisation) on the VALIDATION set.
Trains DT alone, LR alone, and the DT+LR ensemble with default settings (w = 0.5).
This is the "before GWO" reference point.
Output: results/baseline_val.csv
"""
import pandas as pd

import config as C
from src.data_utils import load_split
from src.ensemble import DTLREnsemble, default_params
from src.metrics import evaluate
from src.logger import start_log

start_log("step5_baseline")

X_train, y_train = load_split("train_ready")
X_val, y_val = load_split("val_ready")

ens = DTLREnsemble(default_params()).fit(X_train, y_train)

rows = {
    "DT (default)": evaluate(y_val, ens.dt.predict_proba(X_val)[:, 1]),
    "LR (default)": evaluate(y_val, ens.lr.predict_proba(X_val)[:, 1]),
    "DT+LR ensemble (w=0.5)": evaluate(y_val, ens.predict_proba(X_val)),
}
res = pd.DataFrame(rows).T
res[["TN", "FP", "FN", "TP"]] = res[["TN", "FP", "FN", "TP"]].astype(int)
pd.set_option("display.width", 140)
print("Validation results (baseline)\n")
print(res.round(4).to_string())
res.to_csv(C.RESULTS_DIR / "baseline_val.csv")
print(f"\nSaved: {C.RESULTS_DIR / 'baseline_val.csv'}")
