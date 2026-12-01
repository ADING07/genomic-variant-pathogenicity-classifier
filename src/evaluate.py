"""
Evaluation and Cross-Validation module for CS 184A Final Project.
Computes 5-fold cross-validation metrics (Mean ± Std) for Accuracy, Precision, Recall, and ROC-AUC.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


def run_5fold_cv(model_factory, X, y, n_splits=5, random_state=42):
    """
    Runs 5-Fold Stratified Cross-Validation.

    Parameters:
      model_factory: callable that instantiates a fresh model instance (e.g., lambda: BaselineGradientBoosting())
      X: feature matrix or tensor
      y: labels (0 or 1)
      n_splits: number of folds (default: 5)

    Returns:
      summary_df: DataFrame with fold-by-fold and mean ± std metrics
      all_probs: out-of-fold predicted probabilities
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_metrics = []
    all_probs = np.zeros(len(y))

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fresh model instance
        model = model_factory()
        model.fit(X_train, y_train)

        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        all_probs[test_idx] = probs

        fold_metrics.append({
            "Fold": f"Fold {fold}",
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1-Score": f1_score(y_test, preds),
            "ROC-AUC": roc_auc_score(y_test, probs),
        })

    df_folds = pd.DataFrame(fold_metrics)

    # Compute mean and standard deviation
    means = df_folds.iloc[:, 1:].mean()
    stds = df_folds.iloc[:, 1:].std()

    summary_row = {
        "Fold": "Mean ± Std",
        "Accuracy": f"{means['Accuracy']:.4f} ± {stds['Accuracy']:.4f}",
        "Precision": f"{means['Precision']:.4f} ± {stds['Precision']:.4f}",
        "Recall": f"{means['Recall']:.4f} ± {stds['Recall']:.4f}",
        "F1-Score": f"{means['F1-Score']:.4f} ± {stds['F1-Score']:.4f}",
        "ROC-AUC": f"{means['ROC-AUC']:.4f} ± {stds['ROC-AUC']:.4f}",
    }

    df_report = pd.concat([df_folds, pd.DataFrame([summary_row])], ignore_index=True)
    return df_report, all_probs
