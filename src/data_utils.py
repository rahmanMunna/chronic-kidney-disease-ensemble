"""Loading and cleaning the UCI Chronic Kidney Disease dataset."""
import numpy as np
import pandas as pd

import config as C


def _parse_arff(path):
    """
    Parse the raw UCI .arff file by hand.
    The official file has known typos (stray tabs, a double comma, trailing commas),
    so scipy's ARFF reader fails on it. We clean every token ourselves.
    """
    rows = []
    in_data = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if line.lower().startswith("@data"):
                in_data = True
                continue
            if not in_data:
                continue
            tokens = [t.strip().strip("'\"") for t in line.split(",")]
            if len(tokens) > len(C.COLUMNS):          # drop empty extra tokens
                tokens = [t for t in tokens if t != ""]
            if len(tokens) != len(C.COLUMNS):
                print(f"  [skip] malformed row ({len(tokens)} fields): {line[:60]}")
                continue
            rows.append(tokens)
    return pd.DataFrame(rows, columns=C.COLUMNS)


def _fetch_ucimlrepo():
    """Fallback: download with the official `ucimlrepo` package (needs internet)."""
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=336)
    df = ds.data.original.copy()
    df = df.rename(columns={"wc": "wbcc", "rc": "rbcc"})
    return df[C.COLUMNS].astype(str)


def load_raw():
    if C.RAW_ARFF.exists():
        print(f"Loading local file: {C.RAW_ARFF.name}")
        return _parse_arff(C.RAW_ARFF)
    print("Local .arff not found -> downloading with ucimlrepo ...")
    return _fetch_ucimlrepo()


def clean(df):
    """Strip junk, turn '?' into NaN, encode categoricals to 0/1, cast numerics."""
    df = df.copy()
    for col in df.columns:
        s = df[col].astype(str).str.strip().str.replace("\t", "", regex=False)
        s = s.replace({"?": np.nan, "": np.nan, "nan": np.nan, "None": np.nan})
        df[col] = s

    for col in C.NUMERIC_COLS + C.ORDINAL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col, mapping in C.BINARY_MAPS.items():
        unknown = set(df[col].dropna()) - set(mapping)
        if unknown:
            print(f"  [warn] {col}: unknown values {unknown} -> NaN")
        df[col] = df[col].map(mapping)          # unknown -> NaN

    df[C.TARGET] = df[C.TARGET].map(C.TARGET_MAP)
    if df[C.TARGET].isna().any():
        raise ValueError("Some class labels could not be parsed.")
    df[C.TARGET] = df[C.TARGET].astype(int)
    return df


def load_split(name):
    """Load a saved split: name in {'train','val','test'} plus a suffix."""
    df = pd.read_csv(C.DATA_PROCESSED / f"{name}.csv")
    return df[C.FEATURES], df[C.TARGET]
