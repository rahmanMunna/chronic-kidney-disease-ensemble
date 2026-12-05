"""
STEP 7 - Final evaluation on the untouched TEST set (run this once).
Compares: DT, LR, default ensemble, and the GWO-optimised ensemble.
All models are trained on the SMOTE-balanced training set only.
Pipeline output : models/final_ensemble.joblib
Saved in results/step7_logs/:
  step7_log_<time>.txt
  test_results.csv            all metrics for all 4 models
  test_predictions.csv        per-patient true label, probabilities, prediction
  classification_report.csv   per-class precision / recall / F1 (proposed model)
  confusion_matrix_test.png
  roc_test.png
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report)

import config as C
from src.data_utils import load_split
from src.ensemble import DTLREnsemble, default_params
from src.logger import start_log
from src.metrics import evaluate

OUT = start_log(7, "final_test")

X_train, y_train = load_split("train_ready")
X_test, y_test = load_split("test_ready")

with open(C.MODELS_DIR / "gwo_best_params.json") as f:
    best = json.load(f)["params"]
print("GWO best parameters used:")
for k, v in best.items():
    print(f"  {k:22s} = {v}")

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
print("\nTEST SET RESULTS\n")
print(res.round(4).to_string())
res.round(6).to_csv(OUT / "test_results.csv", index_label="model")

# per-patient predictions
y_pred = gwo_ens.predict(X_test)
preds = pd.DataFrame({"true_label": y_test.values, "predicted_label": y_pred})
for name, p in probas.items():
    preds[f"P(CKD) {name}"] = p.round(6)
preds["correct"] = preds["true_label"] == preds["predicted_label"]
preds.to_csv(OUT / "test_predictions.csv", index_label="test_row")
print(f"\nMisclassified test patients (proposed model): {int((~preds['correct']).sum())}")

report = classification_report(y_test, y_pred, target_names=["not-CKD", "CKD"],
                               output_dict=True)
pd.DataFrame(report).T.round(4).to_csv(OUT / "classification_report.csv")
print("\nClassification report (proposed model):")
print(classification_report(y_test, y_pred, target_names=["not-CKD", "CKD"], digits=4))

disp = ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["not-CKD", "CKD"], cmap="Blues")
disp.ax_.set_title("Confusion matrix - proposed GWO ensemble (test)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix_test.png", dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
for name, p in probas.items():
    RocCurveDisplay.from_predictions(y_test, p, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title("ROC curves - test set")
plt.tight_layout()
plt.savefig(OUT / "roc_test.png", dpi=300)
plt.close()

joblib.dump(gwo_ens, C.MODELS_DIR / "final_ensemble.joblib")
print(f"Saved pipeline file: {C.MODELS_DIR / 'final_ensemble.joblib'}")
print(f"Saved step outputs in: {OUT}")
