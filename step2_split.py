"""
STEP 2 - Stratified split into train / validation / test (70 / 15 / 15).
We split BEFORE imputation and SMOTE so the test set never influences anything.
The test set is NOT touched again until step 7.
Pipeline output : data/processed/train_raw.csv, val_raw.csv, test_raw.csv
Saved in results/step2_logs/:
  step2_log_<time>.txt, split_summary.csv, split_class_distribution.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from src.logger import start_log

OUT = start_log(2, "split")

df = pd.read_csv(C.CLEAN_CSV)

train_val, test = train_test_split(
    df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.SEED)
val_frac = C.VAL_SIZE / (1 - C.TEST_SIZE)
train, val = train_test_split(
    train_val, test_size=val_frac, stratify=train_val[C.TARGET], random_state=C.SEED)

rows = {}
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(C.DATA_PROCESSED / f"{name}_raw.csv", index=False)
    rows[name] = {"records": len(part),
                  "percent_of_data": round(len(part) / len(df) * 100, 2),
                  "CKD": int((part[C.TARGET] == 1).sum()),
                  "not-CKD": int((part[C.TARGET] == 0).sum()),
                  "missing_cells": int(part.isna().sum().sum())}

summary = pd.DataFrame(rows).T
print("Split summary:")
print(summary.to_string())
summary.to_csv(OUT / "split_summary.csv", index_label="split")

summary[["CKD", "not-CKD"]].plot(kind="bar", rot=0, figsize=(6, 4),
                                 color=["#C44E52", "#4C72B0"])
plt.ylabel("Records")
plt.title("Class distribution per split")
plt.tight_layout()
plt.savefig(OUT / "split_class_distribution.png", dpi=300)

print("\nTest set is locked. It will only be used in step7_final_test.py")
print(f"Saved step outputs in: {OUT}")
