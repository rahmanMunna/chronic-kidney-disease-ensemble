# Data-Aware Ensemble Model for CKD Prediction

Binary classification (CKD vs. not-CKD) on the UCI Chronic Kidney Disease dataset.

**Pipeline:** RF imputation → stratified train/val/test split → scaling → SMOTE (train only)
→ Decision Tree + Logistic Regression weighted ensemble → Grey Wolf Optimizer → test evaluation.

## Project structure

```
ckd-ensemble/
├── config.py                 # all settings (paths, seed, split ratios, GWO search space)
├── requirements.txt
├── data/
│   ├── raw/                  # put chronic_kidney_disease_full.arff here
│   └── processed/            # created by the steps
├── models/                   # saved imputer, scaler, best params, final model
├── results/                  # CSV results + figures/
├── src/
│   ├── data_utils.py         # load + clean the raw data
│   ├── rf_imputer.py         # Random-Forest (MissForest-style) imputer
│   ├── ensemble.py           # DT + LR weighted soft-voting ensemble
│   ├── gwo.py                # Grey Wolf Optimizer
│   └── metrics.py            # accuracy, precision, recall, F1, ROC-AUC, log loss
├── step1_load_and_clean.py
├── step2_split.py
├── step3_impute_rf.py
├── step4_scale_smote.py
├── step5_baseline.py
├── step6_gwo_optimize.py
└── step7_final_test.py
```

## Setup (VS Code, Windows)

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset from https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease,
unzip it, and copy `chronic_kidney_disease_full.arff` into `data/raw/`.
(If the file is missing, step 1 tries to download it with `ucimlrepo`.)

## Run (in order)

```bash
python step1_load_and_clean.py
python step2_split.py
python step3_impute_rf.py
python step4_scale_smote.py
python step5_baseline.py
python step6_gwo_optimize.py
python step7_final_test.py
```

## Leakage rules

- Split happens first; the test set is only read in step 7.
- RF imputer and scaler are fitted on the training set only.
- SMOTE is applied to the training set only.
- GWO uses the validation set for its fitness, never the test set.
- The class label is never used for imputation.

## Model notes

| Part | Activation | Loss / criterion |
|---|---|---|
| Logistic Regression | sigmoid | binary cross-entropy + L2 penalty (1/C) |
| Decision Tree | none | Gini impurity or entropy (tuned by GWO) |
| Ensemble | weighted average of probabilities, threshold 0.5 | — |
| GWO fitness | — | (1 − F1_val) + 0.1 × LogLoss_val |

GWO tunes: DT max_depth, min_samples_split, min_samples_leaf, criterion; LR C; ensemble weight w (0.2–0.8).
