"""Evaluation metrics. CKD (label 1) is the positive class."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss, precision_score, recall_score,
                             roc_auc_score)


def evaluate(y_true, proba, threshold=0.5):
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "LogLoss": log_loss(y_true, np.clip(proba, 1e-7, 1 - 1e-7), labels=[0, 1]),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
