"""
Weighted soft-voting ensemble of Decision Tree (DT) + Logistic Regression (LR).

    P_final(CKD) = w * P_DT(CKD) + (1 - w) * P_LR(CKD)
    prediction   = CKD if P_final >= 0.5 else not-CKD

"Activation" and "loss" in this model
- Logistic Regression: sigmoid activation  p = 1 / (1 + e^-(w.x + b)),
  trained by minimising binary cross-entropy (log loss) + L2 penalty (strength 1/C).
- Decision Tree: no activation function. Splits are chosen by an impurity
  criterion - Gini impurity or entropy (information gain).
- Ensemble: combines the two probability outputs with weight w.
  GWO tunes w and the hyperparameters by minimising a validation loss.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import config as C


def decode_params(vec):
    """Turn a GWO position vector into readable hyperparameters."""
    p = dict(zip(C.GWO_SPACE.keys(), vec))
    return {
        "dt_max_depth": int(round(p["dt_max_depth"])),
        "dt_min_samples_split": int(round(p["dt_min_samples_split"])),
        "dt_min_samples_leaf": int(round(p["dt_min_samples_leaf"])),
        "dt_criterion": "entropy" if p["dt_criterion"] >= 0.5 else "gini",
        "lr_C": float(10 ** p["lr_log10_C"]),
        "w_dt": float(p["w_dt"]),
    }


def default_params():
    """Untuned baseline: sklearn defaults and equal weights."""
    return {
        "dt_max_depth": None, "dt_min_samples_split": 2, "dt_min_samples_leaf": 1,
        "dt_criterion": "gini", "lr_C": 1.0, "w_dt": 0.5,
    }


class DTLREnsemble:
    def __init__(self, params, random_state=C.SEED):
        self.params = params
        self.dt = DecisionTreeClassifier(
            max_depth=params["dt_max_depth"],
            min_samples_split=params["dt_min_samples_split"],
            min_samples_leaf=params["dt_min_samples_leaf"],
            criterion=params["dt_criterion"],
            random_state=random_state,
        )
        self.lr = LogisticRegression(
            C=params["lr_C"], solver="lbfgs", max_iter=5000,
            random_state=random_state,
        )
        self.w = params["w_dt"]

    def fit(self, X, y):
        self.dt.fit(X, y)
        self.lr.fit(X, y)
        return self

    def predict_proba(self, X):
        """Return P(CKD) for each patient."""
        p_dt = self.dt.predict_proba(X)[:, 1]
        p_lr = self.lr.predict_proba(X)[:, 1]
        return self.w * p_dt + (1 - self.w) * p_lr

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
