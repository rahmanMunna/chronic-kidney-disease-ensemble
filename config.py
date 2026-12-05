"""
Central configuration for the CKD ensemble project.
Every step script imports from here, so change settings in ONE place.
"""
from pathlib import Path

# ---------------------------------------------------------------- reproducibility
SEED = 42

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RAW_ARFF = DATA_RAW / "chronic_kidney_disease_full.arff"
CLEAN_CSV = DATA_PROCESSED / "ckd_clean.csv"

for d in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def step_dir(n):
    """Folder for everything a step produces: results/step<n>_logs/"""
    d = RESULTS_DIR / f"step{n}_logs"
    d.mkdir(parents=True, exist_ok=True)
    return d

# ---------------------------------------------------------------- split ratios
# 70% train / 15% validation / 15% test  (stratified)  -> 280 / 60 / 60 records
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# ---------------------------------------------------------------- columns
TARGET = "class"  # 1 = CKD (positive class), 0 = not-CKD

COLUMNS = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "htn", "dm", "cad", "appet",
    "pe", "ane", "class",
]

# continuous numeric features
NUMERIC_COLS = ["age", "bp", "bgr", "bu", "sc", "sod", "pot",
                "hemo", "pcv", "wbcc", "rbcc"]

# ordinal features: numeric, but only a few valid values
ORDINAL_COLS = ["sg", "al", "su"]
ORDINAL_VALUES = {
    "sg": [1.005, 1.010, 1.015, 1.020, 1.025],
    "al": [0, 1, 2, 3, 4, 5],
    "su": [0, 1, 2, 3, 4, 5],
}

# binary categorical features, mapped to 0/1
BINARY_MAPS = {
    "rbc":   {"normal": 0, "abnormal": 1},
    "pc":    {"normal": 0, "abnormal": 1},
    "pcc":   {"notpresent": 0, "present": 1},
    "ba":    {"notpresent": 0, "present": 1},
    "htn":   {"no": 0, "yes": 1},
    "dm":    {"no": 0, "yes": 1},
    "cad":   {"no": 0, "yes": 1},
    "appet": {"good": 0, "poor": 1},
    "pe":    {"no": 0, "yes": 1},
    "ane":   {"no": 0, "yes": 1},
}
BINARY_COLS = list(BINARY_MAPS.keys())
TARGET_MAP = {"notckd": 0, "ckd": 1}

FEATURES = [c for c in COLUMNS if c != TARGET]     # 24 input features
SCALE_COLS = NUMERIC_COLS + ORDINAL_COLS            # standardised (needed by LR)

# ---------------------------------------------------------------- RF imputer
RF_IMPUTER = dict(n_estimators=100, max_iter=10, tol=1e-3)

# ---------------------------------------------------------------- GWO
GWO = dict(n_wolves=20, max_iter=40)

# Search space:  name -> (lower, upper)
GWO_SPACE = {
    "dt_max_depth":         (2, 15),     # int
    "dt_min_samples_split": (2, 20),     # int
    "dt_min_samples_leaf":  (1, 10),     # int
    "dt_criterion":         (0, 1),      # <0.5 -> gini, >=0.5 -> entropy
    "lr_log10_C":           (-3, 3),     # C = 10**x  (inverse regularisation)
    "w_dt":                 (0.2, 0.8),  # ensemble weight of DT (LR gets 1 - w)
}
# Fitness = (1 - F1_val) + LAMBDA_LOGLOSS * LogLoss_val   (lower is better)
LAMBDA_LOGLOSS = 0.1
