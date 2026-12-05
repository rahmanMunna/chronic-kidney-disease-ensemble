"""
STEP 4 - Standardise features, then balance the TRAINING set with SMOTE.
- StandardScaler (fit on train only) is needed by Logistic Regression.
  Binary 0/1 columns are left as they are.
- SMOTE-NC (SMOTE for mixed numeric + categorical data) creates synthetic
  not-CKD records ONLY in the training set. Validation and test stay real.
Pipeline output : data/processed/{train,val,test}_ready.csv, models/scaler.joblib
Saved in results/step4_logs/:
  step4_log_<time>.txt, class_balance.csv, scaler_parameters.csv, class_balance.png
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import StandardScaler

import config as C
from src.data_utils import load_split
from src.logger import start_log

OUT = start_log(4, "scale_smote")

X_train, y_train = load_split("train_imputed")
X_val, y_val = load_split("val_imputed")
X_test, y_test = load_split("test_imputed")

scaler = StandardScaler().fit(X_train[C.SCALE_COLS])


def scale(X):
    X = X.copy()
    X[C.SCALE_COLS] = scaler.transform(X[C.SCALE_COLS])
    return X


X_train_s, X_val_s, X_test_s = scale(X_train), scale(X_val), scale(X_test)

cat_idx = [C.FEATURES.index(c) for c in C.BINARY_COLS]
smote = SMOTENC(categorical_features=cat_idx, random_state=C.SEED, k_neighbors=5)
X_bal, y_bal = smote.fit_resample(X_train_s, y_train)

balance = pd.DataFrame({
    "before_SMOTE": [int((y_train == 1).sum()), int((y_train == 0).sum()), len(y_train)],
    "after_SMOTE": [int((y_bal == 1).sum()), int((y_bal == 0).sum()), len(y_bal)],
}, index=["CKD", "not-CKD", "total"])
balance["synthetic_added"] = balance["after_SMOTE"] - balance["before_SMOTE"]
print("Training set class balance:")
print(balance.to_string())
balance.to_csv(OUT / "class_balance.csv", index_label="class")

pd.DataFrame({"feature": C.SCALE_COLS, "mean": scaler.mean_,
              "std": scaler.scale_}).to_csv(OUT / "scaler_parameters.csv", index=False)

balance.loc[["CKD", "not-CKD"], ["before_SMOTE", "after_SMOTE"]].T.plot(
    kind="bar", rot=0, figsize=(5.5, 4), color=["#C44E52", "#4C72B0"])
plt.ylabel("Records")
plt.title("Training set: before vs after SMOTE")
plt.tight_layout()
plt.savefig(OUT / "class_balance.png", dpi=300)

for name, X, y in [("train", X_bal, y_bal), ("val", X_val_s, y_val),
                   ("test", X_test_s, y_test)]:
    out = pd.concat([pd.DataFrame(X, columns=C.FEATURES).reset_index(drop=True),
                     pd.Series(y, name=C.TARGET).reset_index(drop=True)], axis=1)
    out.to_csv(C.DATA_PROCESSED / f"{name}_ready.csv", index=False)
    print(f"Saved {name}_ready.csv  ({len(out)} records)")

joblib.dump(scaler, C.MODELS_DIR / "scaler.joblib")
print(f"Saved step outputs in: {OUT}")
