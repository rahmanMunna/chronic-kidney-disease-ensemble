"""
STEP 3 - Fill missing values with the Random-Forest imputer.
fit on TRAIN features only -> transform train, val, test.
Output: data/processed/{train,val,test}_imputed.csv, models/rf_imputer.joblib
"""
import joblib
import pandas as pd

import config as C
from src.data_utils import load_split
from src.rf_imputer import RFImputer, snap_to_valid
from src.logger import start_log

start_log("step3_impute_rf")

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

for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val),("test", X_test, y_test)]:
    before = X.isna().sum().sum()
    X_imp = snap_to_valid(imputer.transform(X), C.BINARY_COLS, C.ORDINAL_VALUES)
    out = pd.concat([X_imp.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    out.to_csv(C.DATA_PROCESSED / f"{name}_imputed.csv", index=False)
    print(f"{name:5s}: missing before = {before:4d} -> after = {X_imp.isna().sum().sum()}")

joblib.dump(imputer, C.MODELS_DIR / "rf_imputer.joblib")
print(f"\nSaved imputer: {C.MODELS_DIR / 'rf_imputer.joblib'}")
