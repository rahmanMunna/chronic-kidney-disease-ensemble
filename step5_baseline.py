"""
STEP 5 - Baseline (no optimisation).
Trains DT alone, LR alone, and the DT+LR ensemble with default settings (w = 0.5)
on the balanced TRAINING set, and scores them on TRAIN and VALIDATION.
This is the "before GWO" reference point. Test is not used.
Saved in results/step5_logs/:
  step5_log_<time>.txt
  baseline_results.csv        all metrics, train and validation
  baseline_val_predictions.csv  per-patient validation probabilities
  baseline_comparison.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C
from src.data_utils import load_split
from src.ensemble import DTLREnsemble, default_params
from src.logger import start_log
from src.metrics import evaluate

OUT = start_log(5, "baseline")

X_train, y_train = load_split("train_ready")
X_val, y_val = load_split("val_ready")

ens = DTLREnsemble(default_params()).fit(X_train, y_train)
models = {
    "DT (default)": lambda X: ens.dt.predict_proba(X)[:, 1],
    "LR (default)": lambda X: ens.lr.predict_proba(X)[:, 1],
    "DT+LR ensemble (w=0.5)": ens.predict_proba,
}

rows = []
for name, proba in models.items():
    for split, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
        rows.append({"model": name, "split": split, **evaluate(y, proba(X))})
res = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print("Baseline results (trained on train, scored on train and validation)\n")
print(res.round(4).to_string(index=False))
res.round(6).to_csv(OUT / "baseline_results.csv", index=False)

preds = pd.DataFrame({"true_label": y_val.values})
for name, proba in models.items():
    preds[f"P(CKD) {name}"] = proba(X_val).round(6)
preds.to_csv(OUT / "baseline_val_predictions.csv", index_label="val_row")

val = res[res["split"] == "validation"].set_index("model")
val[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].T.plot(
    kind="bar", rot=0, figsize=(8, 4))
plt.ylim(0.8, 1.01)
plt.ylabel("Score")
plt.title("Baseline models - validation set")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8,
           frameon=False)
plt.tight_layout()
plt.savefig(OUT / "baseline_comparison.png", dpi=300)

print(f"\nSaved step outputs in: {OUT}")
