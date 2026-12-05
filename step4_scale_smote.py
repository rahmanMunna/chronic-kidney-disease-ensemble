"""
STEP 4 - Standardise features, then balance the TRAINING set with SMOTE.
- StandardScaler (fit on train only) is needed by Logistic Regression.
  Binary 0/1 columns are left as they are.
- SMOTE-NC (SMOTE for mixed numeric + categorical data) creates synthetic
  not-CKD records ONLY in the training set. Validation and test stay real.
Output: data/processed/train_ready.csv (balanced), val_ready.csv, test_ready.csv
"""
import joblib
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import StandardScaler

import config as C
from src.data_utils import load_split
from src.logger import start_log

start_log("step4_scale_smote")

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

print("Training set class counts")
print(f"  before SMOTE: CKD = {(y_train == 1).sum()}, not-CKD = {(y_train == 0).sum()}")
print(f"  after  SMOTE: CKD = {(y_bal == 1).sum()}, not-CKD = {(y_bal == 0).sum()}")

for name, X, y in [("train", X_bal, y_bal), ("val", X_val_s, y_val),
                   ("test", X_test_s, y_test)]:
    out = pd.concat([pd.DataFrame(X, columns=C.FEATURES).reset_index(drop=True),
                     pd.Series(y, name=C.TARGET).reset_index(drop=True)], axis=1)
    out.to_csv(C.DATA_PROCESSED / f"{name}_ready.csv", index=False)
    print(f"Saved {name}_ready.csv  ({len(out)} records)")

joblib.dump(scaler, C.MODELS_DIR / "scaler.joblib")
