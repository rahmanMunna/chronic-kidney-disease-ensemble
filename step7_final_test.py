"""
STEP 7 - Final evaluation on the untouched TEST set (run this once).
Compares: DT, LR, default ensemble, and the GWO-optimised ensemble.
All models are trained on the SMOTE-balanced training set only.
Output: results/test_results.csv, confusion matrix + ROC curve figures,
        models/final_ensemble.joblib
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

import config as C
from src.data_utils import load_split
from src.ensemble import DTLREnsemble, default_params
from src.metrics import evaluate
from src.logger import start_log

start_log("step7_final_test")

X_train, y_train = load_split("train_ready")
X_test, y_test = load_split("test_ready")

with open(C.MODELS_DIR / "gwo_best_params.json") as f:
    best = json.load(f)["params"]

default_ens = DTLREnsemble(default_params()).fit(X_train, y_train)
gwo_ens = DTLREnsemble(best).fit(X_train, y_train)

probas = {
    "DT (GWO-tuned)": gwo_ens.dt.predict_proba(X_test)[:, 1],
    "LR (GWO-tuned)": gwo_ens.lr.predict_proba(X_test)[:, 1],
    "DT+LR ensemble (default)": default_ens.predict_proba(X_test),
    "DT+LR ensemble (GWO) - proposed": gwo_ens.predict_proba(X_test),
}
res = pd.DataFrame({name: evaluate(y_test, p) for name, p in probas.items()}).T
res[["TN", "FP", "FN", "TP"]] = res[["TN", "FP", "FN", "TP"]].astype(int)
pd.set_option("display.width", 160)
print("TEST SET RESULTS\n")
print(res.round(4).to_string())
res.to_csv(C.RESULTS_DIR / "test_results.csv")

# confusion matrix of the proposed model
y_pred = gwo_ens.predict(X_test)
disp = ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["not-CKD", "CKD"], cmap="Blues")
disp.ax_.set_title("Confusion matrix - proposed GWO ensemble (test)")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "confusion_matrix_test.png", dpi=300)
plt.close()

# ROC curves for all models
fig, ax = plt.subplots(figsize=(6, 5))
for name, p in probas.items():
    RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title("ROC curves - test set")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "roc_test.png", dpi=300)
plt.close()

joblib.dump(gwo_ens, C.MODELS_DIR / "final_ensemble.joblib")
print(f"\nSaved: {C.RESULTS_DIR / 'test_results.csv'}")
print(f"Saved: {C.FIG_DIR / 'confusion_matrix_test.png'}, {C.FIG_DIR / 'roc_test.png'}")
