"""
Random-Forest based missing-value imputation (MissForest-style).

How it works
1. Start by filling gaps with simple values (median for numeric, mode for categorical).
2. For every feature, train a Random Forest that predicts that feature from all the
   other features, using only the rows where the feature is actually observed.
   - categorical / binary / ordinal features -> RandomForestClassifier
   - continuous features                       -> RandomForestRegressor
3. Replace the missing entries with the RF predictions. Repeat until the imputed
   values stop changing (or max_iter is reached).

Leakage rule: fit() is called on the TRAINING set only. Validation and test sets
are filled with transform(), using the forests learned from training data.
The class label is never used for imputation.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


class RFImputer:
    def __init__(self, categorical_cols, n_estimators=100, max_iter=10, tol=1e-3,
                 random_state=42):
        self.categorical_cols = list(categorical_cols)
        self.n_estimators = n_estimators
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # ------------------------------------------------------------------ helpers
    def _initial_fill(self, X):
        X = X.copy()
        for col in X.columns:
            X[col] = X[col].fillna(self.fill_values_[col])
        return X

    def _new_model(self, col):
        if col in self.categorical_cols:
            return RandomForestClassifier(n_estimators=self.n_estimators,
                                          random_state=self.random_state, n_jobs=-1)
        return RandomForestRegressor(n_estimators=self.n_estimators,
                                     random_state=self.random_state, n_jobs=-1)

    # ------------------------------------------------------------------ fit
    def fit(self, X):
        X = X.copy()
        self.columns_ = list(X.columns)
        self.fill_values_ = {
            c: (X[c].mode().iloc[0] if c in self.categorical_cols else X[c].median())
            for c in self.columns_
        }
        mask = X.isna()
        # impute columns with fewest missing values first
        self.order_ = mask.sum().sort_values().index.tolist()
        X_imp = self._initial_fill(X)
        self.models_ = {}
        self.history_ = []

        for it in range(1, self.max_iter + 1):
            X_old = X_imp.copy()
            for col in self.order_:
                obs = ~mask[col]
                others = [c for c in self.columns_ if c != col]
                model = self._new_model(col)
                y_obs = X_imp.loc[obs, col]
                if col in self.categorical_cols:
                    y_obs = y_obs.astype(int)
                model.fit(X_imp.loc[obs, others], y_obs)
                self.models_[col] = model
                if mask[col].any():
                    X_imp.loc[mask[col], col] = model.predict(X_imp.loc[mask[col], others])

            # convergence: normalised change of imputed values
            num = [c for c in self.columns_ if c not in self.categorical_cols]
            diff = ((X_imp[num] - X_old[num]) ** 2).sum().sum()
            denom = (X_imp[num] ** 2).sum().sum() + 1e-12
            change = diff / denom
            self.history_.append({"iteration": it, "relative_change": change})
            print(f"  RF-imputer iter {it:2d}: relative change = {change:.6f}")
            if it > 1 and change < self.tol:
                break

        self.n_iter_ = it
        return self

    # ------------------------------------------------------------------ transform
    def transform(self, X, n_iter=5):
        X = X[self.columns_].copy()
        mask = X.isna()
        if not mask.values.any():
            return X
        X_imp = self._initial_fill(X)
        for _ in range(n_iter):
            for col in self.order_:
                if mask[col].any():
                    others = [c for c in self.columns_ if c != col]
                    X_imp.loc[mask[col], col] = self.models_[col].predict(
                        X_imp.loc[mask[col], others])
        return X_imp

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def snap_to_valid(X, binary_cols, ordinal_values):
    """Make sure imputed categorical values are valid (0/1, or allowed ordinal levels)."""
    X = X.copy()
    for col in binary_cols:
        X[col] = X[col].round().clip(0, 1).astype(int)
    for col, levels in ordinal_values.items():
        levels = np.array(levels, dtype=float)
        X[col] = X[col].apply(lambda v: levels[np.abs(levels - v).argmin()])
    return X
