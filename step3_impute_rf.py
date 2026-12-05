"""
STEP 3 - Fill missing values with the Random-Forest imputer.
fit on TRAIN features only -> transform train, val, test.
Pipeline output : data/processed/{train,val,test}_imputed.csv, models/rf_imputer.joblib
Saved in results/step3_logs/:
  step3_log_<time>.txt
  imputation_summary.csv       missing cells before / after for each split
  imputer_convergence.csv      relative change per RF-imputer iteration
  imputed_values_train.csv     every filled cell in train (row, feature, value)
  imputer_convergence.png
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C
from src.data_utils import load_split
from src.logger import start_log
from src.rf_imputer import RFImputer, snap_to_valid

OUT = start_log(3, "impute_rf")

X_train, y_train = load_split("train_raw")
X_val, y_val = load_split("val_raw")
X_test, y_test = load_split("test_raw")

imputer = RFImputer(
    categorical_cols=C.BINARY_COLS + C.ORDINAL_COLS,
    n_estimators=C.RF_IMPUTER["n_estimators"],
    max_iter=C.RF_IMPUTER["max_iter"],
    tol=C.RF_IMPUTER["tol"],
    random_state=C.SEED,
)
print("Fitting RF imputer on the training set ...")
imputer.fit(X_train)

rows = {}
imputed = {}
for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val),
                   ("test", X_test, y_test)]:
    X_imp = snap_to_valid(imputer.transform(X), C.BINARY_COLS, C.ORDINAL_VALUES)
    imputed[name] = X_imp
    out = pd.concat([X_imp.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    out.to_csv(C.DATA_PROCESSED / f"{name}_imputed.csv", index=False)
    rows[name] = {"missing_before": int(X.isna().sum().sum()),
                  "missing_after": int(X_imp.isna().sum().sum())}

summary = pd.DataFrame(rows).T
print("\nImputation summary:")
print(summary.to_string())
summary.to_csv(OUT / "imputation_summary.csv", index_label="split")

hist = pd.DataFrame(imputer.history_)
hist.to_csv(OUT / "imputer_convergence.csv", index=False)

# every value the imputer filled in the training set
mask = X_train.reset_index(drop=True).isna()
filled = imputed["train"].reset_index(drop=True)
cells = [{"row": r, "feature": c, "imputed_value": filled.at[r, c]}
         for c in mask.columns for r in mask.index[mask[c]]]
pd.DataFrame(cells).to_csv(OUT / "imputed_values_train.csv", index=False)

plt.figure(figsize=(5.5, 3.5))
plt.plot(hist["iteration"], hist["relative_change"], marker="o")
plt.xlabel("Iteration")
plt.ylabel("Relative change")
plt.title("RF imputer convergence (train)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "imputer_convergence.png", dpi=300)

joblib.dump(imputer, C.MODELS_DIR / "rf_imputer.joblib")
print(f"\nSaved imputer: {C.MODELS_DIR / 'rf_imputer.joblib'}")
print(f"Saved step outputs in: {OUT}")
