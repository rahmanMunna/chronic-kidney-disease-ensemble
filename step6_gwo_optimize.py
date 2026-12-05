"""
STEP 6 - Optimise the ensemble with the Grey Wolf Optimizer (GWO).
GWO searches DT hyperparameters, LR regularisation C, and the ensemble weight w.
Every candidate is trained on TRAIN and scored on VALIDATION. Test is not used.

Fitness (minimised) = (1 - F1_val) + lambda * LogLoss_val
  - F1 for CKD detection is the main goal
  - log loss (binary cross-entropy) breaks ties and rewards confident, correct
    probabilities, because F1 often hits 1.0 on this small validation set

Pipeline output : models/gwo_best_params.json (used by step 7)
Saved in results/step6_logs/:
  step6_log_<time>.txt        full terminal output
  gwo_search_space.csv        lower / upper bound of every tuned parameter
  gwo_iterations.csv          one row per iteration: leaders' fitness
                              + current best (alpha) hyperparameters
  gwo_all_evaluations.csv     every candidate GWO tried, with its
                              hyperparameters and validation metrics
  gwo_best_summary.csv        best params + validation metrics
  gwo_convergence.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C
from src.data_utils import load_split
from src.ensemble import DTLREnsemble, decode_params
from src.gwo import gwo
from src.logger import start_log
from src.metrics import evaluate

OUT = start_log(6, "gwo_optimize")

X_train, y_train = load_split("train_ready")
X_val, y_val = load_split("val_ready")

all_evals = []      # every candidate tried
iter_rows = []      # one row per iteration


def fitness(vec, iteration, wolf):
    params = decode_params(vec)
    model = DTLREnsemble(params).fit(X_train, y_train)
    m = evaluate(y_val, model.predict_proba(X_val))
    fit = (1 - m["F1"]) + C.LAMBDA_LOGLOSS * m["LogLoss"]
    all_evals.append({"eval_no": len(all_evals) + 1, "iteration": iteration,
                      "wolf": wolf + 1, **params,
                      **{k: m[k] for k in ("Accuracy", "Precision", "Recall", "F1",
                                           "ROC-AUC", "LogLoss", "TN", "FP", "FN", "TP")},
                      "fitness": fit})
    return fit


def on_iter(rec):
    best = decode_params(rec.pop("alpha_position"))
    iter_rows.append({**rec, **{f"best_{k}": v for k, v in best.items()}})


lower = [lo for lo, hi in C.GWO_SPACE.values()]
upper = [hi for lo, hi in C.GWO_SPACE.values()]

pd.DataFrame(C.GWO_SPACE, index=["lower", "upper"]).T.to_csv(
    OUT / "gwo_search_space.csv", index_label="parameter")
print("Search space:")
for k, (lo, hi) in C.GWO_SPACE.items():
    print(f"  {k:22s} [{lo}, {hi}]")
print(f"Fitness = (1 - F1_val) + {C.LAMBDA_LOGLOSS} x LogLoss_val   (lower is better)")
print(f"Training records = {len(X_train)}, validation records = {len(X_val)}")
print(f"\nRunning GWO: {C.GWO['n_wolves']} wolves x {C.GWO['max_iter']} iterations "
      f"(iteration 0 = random initial pack)\n")

best_vec, best_fit, curve = gwo(fitness, lower, upper,
                                n_wolves=C.GWO["n_wolves"],
                                max_iter=C.GWO["max_iter"], seed=C.SEED,
                                on_iter=on_iter)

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
print(f"\nTotal candidates evaluated: {len(all_evals)}")

# ---------------------------------------------------------------- save tables
pd.DataFrame(iter_rows).round(6).to_csv(OUT / "gwo_iterations.csv", index=False)
pd.DataFrame(all_evals).round(6).to_csv(OUT / "gwo_all_evaluations.csv", index=False)
summary = {**{f"param_{k}": v for k, v in best.items()}, "fitness": best_fit,
           **{f"val_{k}": v for k, v in val_metrics.items()}}
pd.Series(summary, name="value").to_csv(OUT / "gwo_best_summary.csv")

with open(C.MODELS_DIR / "gwo_best_params.json", "w") as f:
    json.dump({"params": best, "fitness": best_fit,
               "val_metrics": val_metrics, "curve": curve}, f, indent=2)

# ---------------------------------------------------------------- convergence plot
it = pd.DataFrame(iter_rows)
plt.figure(figsize=(6.5, 4))
plt.plot(it["iteration"], it["alpha_fitness"], marker="o", ms=3, label="best (alpha)")
plt.plot(it["iteration"], it["pack_mean_fitness"], ls="--", label="pack mean")
plt.xlabel("Iteration")
plt.ylabel("Fitness (lower is better)")
plt.title("GWO convergence")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "gwo_convergence.png", dpi=300)

print(f"\nSaved pipeline file: {C.MODELS_DIR / 'gwo_best_params.json'}")
print(f"Saved step outputs in: {OUT}")
