"""
STEP 6 - Optimise the ensemble with the Grey Wolf Optimizer (GWO).
GWO searches DT hyperparameters, LR regularisation C, and the ensemble weight w.
Every candidate is trained on TRAIN and scored on VALIDATION. Test is not used.

Fitness (minimised) = (1 - F1_val) + lambda * LogLoss_val
  - F1 for CKD detection is the main goal
  - log loss (binary cross-entropy) breaks ties and rewards confident, correct
    probabilities, because F1 often hits 1.0 on this small validation set
Output: models/gwo_best_params.json, results/figures/gwo_convergence.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from src.data_utils import load_split
from src.ensemble import DTLREnsemble, decode_params
from src.gwo import gwo
from src.metrics import evaluate

X_train, y_train = load_split("train_ready")
X_val, y_val = load_split("val_ready")


def fitness(vec):
    params = decode_params(vec)
    model = DTLREnsemble(params).fit(X_train, y_train)
    m = evaluate(y_val, model.predict_proba(X_val))
    return (1 - m["F1"]) + C.LAMBDA_LOGLOSS * m["LogLoss"]


lower = [lo for lo, hi in C.GWO_SPACE.values()]
upper = [hi for lo, hi in C.GWO_SPACE.values()]

print(f"Running GWO: {C.GWO['n_wolves']} wolves x {C.GWO['max_iter']} iterations\n")
best_vec, best_fit, curve = gwo(fitness, lower, upper,
                                n_wolves=C.GWO["n_wolves"],
                                max_iter=C.GWO["max_iter"], seed=C.SEED)

best = decode_params(best_vec)
model = DTLREnsemble(best).fit(X_train, y_train)
val_metrics = evaluate(y_val, model.predict_proba(X_val))

print("\nBest hyperparameters found by GWO:")
for k, v in best.items():
    print(f"  {k:22s} = {v}")
print(f"\nBest fitness = {best_fit:.5f}")
print("Validation metrics with best params:")
for k, v in val_metrics.items():
    print(f"  {k:10s} = {v:.4f}" if isinstance(v, float) else f"  {k:10s} = {v}")

with open(C.MODELS_DIR / "gwo_best_params.json", "w") as f:
    json.dump({"params": best, "fitness": best_fit,
               "val_metrics": val_metrics, "curve": curve}, f, indent=2)

plt.figure(figsize=(6, 4))
plt.plot(range(1, len(curve) + 1), curve, marker="o", markersize=3)
plt.xlabel("Iteration")
plt.ylabel("Best fitness (lower is better)")
plt.title("GWO convergence")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(C.FIG_DIR / "gwo_convergence.png", dpi=300)
print(f"\nSaved: {C.MODELS_DIR / 'gwo_best_params.json'}")
print(f"Saved: {C.FIG_DIR / 'gwo_convergence.png'}")
