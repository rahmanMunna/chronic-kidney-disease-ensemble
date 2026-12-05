"""
STEP 2 - Stratified split into train / validation / test (70 / 15 / 15).
We split BEFORE imputation and SMOTE so the test set never influences anything.
The test set is saved once and NOT touched again until step 7.
Output: data/processed/train_raw.csv, val_raw.csv, test_raw.csv
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from src.logger import start_log

start_log("step2_split")

df = pd.read_csv(C.CLEAN_CSV)

train_val, test = train_test_split(
    df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.SEED)
val_frac = C.VAL_SIZE / (1 - C.TEST_SIZE)
train, val = train_test_split(
    train_val, test_size=val_frac, stratify=train_val[C.TARGET], random_state=C.SEED)

for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(C.DATA_PROCESSED / f"{name}_raw.csv", index=False)
    vc = part[C.TARGET].value_counts()
    print(f"{name:5s}: {len(part):3d} records | CKD = {vc.get(1, 0):3d}, "
          f"not-CKD = {vc.get(0, 0):3d} | missing cells = {part.isna().sum().sum()}")

print("\nTest set is locked. It will only be used in step7_final_test.py")
