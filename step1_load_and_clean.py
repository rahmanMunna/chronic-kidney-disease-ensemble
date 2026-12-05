"""
STEP 1 - Load the raw UCI CKD data, clean it, and look at it.
Output: data/processed/ckd_clean.csv, results/figures/missing_values.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from src.data_utils import clean, load_raw
from src.logger import start_log

start_log("step1_load_and_clean")

raw = load_raw()
df = clean(raw)
df.to_csv(C.CLEAN_CSV, index=False)

print(f"\nShape: {df.shape}  (records, columns)")
counts = df[C.TARGET].value_counts()
print(f"Class counts:  CKD = {counts.get(1, 0)},  not-CKD = {counts.get(0, 0)}")

missing = df[C.FEATURES].isna().sum().sort_values(ascending=False)
print(f"\nTotal missing cells: {missing.sum()}  "
      f"| complete rows: {df.dropna().shape[0]} of {len(df)}")
print("\nMissing values per feature:")
print(missing.to_string())

plt.figure(figsize=(10, 4))
missing.plot(kind="bar", color="#4C72B0")
plt.ylabel("Missing values")
plt.title("Missing values per feature (UCI CKD dataset)")
plt.tight_layout()
plt.savefig(C.FIG_DIR / "missing_values.png", dpi=300)
print(f"\nSaved: {C.CLEAN_CSV}\nSaved: {C.FIG_DIR / 'missing_values.png'}")
