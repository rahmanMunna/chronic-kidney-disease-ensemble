"""
STEP 1 - Load the raw UCI CKD data, clean it, and look at it.
Pipeline output : data/processed/ckd_clean.csv
Saved in results/step1_logs/:
  step1_log_<time>.txt      terminal output
  dataset_summary.csv       records, features, class counts, missing cells
  missing_values.csv        missing count and % per feature
  feature_types.csv         type of each feature
  sample_rows.csv           first 10 cleaned rows
  missing_values.png        bar chart
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C
from src.data_utils import clean, load_raw
from src.logger import start_log

OUT = start_log(1, "load_and_clean")

raw = load_raw()
df = clean(raw)
df.to_csv(C.CLEAN_CSV, index=False)

counts = df[C.TARGET].value_counts()
missing = df[C.FEATURES].isna().sum().sort_values(ascending=False)

summary = pd.Series({
    "records": len(df),
    "input_features": len(C.FEATURES),
    "CKD (1)": int(counts.get(1, 0)),
    "not-CKD (0)": int(counts.get(0, 0)),
    "total_missing_cells": int(missing.sum()),
    "complete_rows": len(df.dropna()),
}, name="value")
print("Dataset summary:")
print(summary.to_string())

miss_tbl = pd.DataFrame({"missing": missing,
                         "missing_%": (missing / len(df) * 100).round(2)})
print("\nMissing values per feature:")
print(miss_tbl.to_string())

types = pd.DataFrame({"feature": C.FEATURES,
                      "type": ["numeric" if c in C.NUMERIC_COLS else
                               "ordinal" if c in C.ORDINAL_COLS else "binary"
                               for c in C.FEATURES]})

summary.to_csv(OUT / "dataset_summary.csv")
miss_tbl.to_csv(OUT / "missing_values.csv", index_label="feature")
types.to_csv(OUT / "feature_types.csv", index=False)
df.head(10).to_csv(OUT / "sample_rows.csv", index=False)

plt.figure(figsize=(10, 4))
missing.plot(kind="bar", color="#4C72B0")
plt.ylabel("Missing values")
plt.title("Missing values per feature (UCI CKD dataset)")
plt.tight_layout()
plt.savefig(OUT / "missing_values.png", dpi=300)

print(f"\nSaved pipeline file: {C.CLEAN_CSV}")
print(f"Saved step outputs in: {OUT}")
