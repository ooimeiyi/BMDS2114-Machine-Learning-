"""Train and evaluate a multinomial logistic regression baseline.

Run preprocessing.py first. The target has three categorical severity classes,
so logistic regression is the appropriate linear classification baseline;
ordinary linear regression is not suitable for these labels.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from preprocessing import TARGET_NAMES, load_split

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "logistic_regression"
RANDOM_STATE = 42
FINAL_ROWS = 500_000  # stratified sample; set to None to fit on all training rows
TEST_BATCH_ROWS = 100_000
LABELS = [0, 1, 2]
NAMES = [TARGET_NAMES[i] for i in LABELS]

# Standardised numerical inputs and one-hot categories are prepared by
# preprocessing.py. Balanced weights help this baseline account for class skew.
BASELINE_PARAMS = {"C": 1.0, "solver": "lbfgs", "max_iter": 300,
                   "class_weight": "balanced", "random_state": RANDOM_STATE}


def stratified_rows(y, n):
    if n is None or n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n,
                              stratify=y, random_state=RANDOM_STATE)
    return np.sort(idx)


def evaluate(model, X, y):
    """Evaluate in batches to limit temporary prediction memory on the large test set."""
    pred_parts, proba_parts = [], []
    for start in range(0, len(X), TEST_BATCH_ROWS):
        batch = X.iloc[start:start + TEST_BATCH_ROWS]
        pred_parts.append(model.predict(batch))
        proba_parts.append(model.predict_proba(batch))
    pred, proba = np.concatenate(pred_parts), np.vstack(proba_parts)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "roc_auc_macro": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
    }
    return metrics, pred


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    X_train, X_test, y_train, y_test = load_split()
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()
    fit_idx = stratified_rows(y_train, FINAL_ROWS)
    X_fit = X_train.iloc[fit_idx].reset_index(drop=True)
    y_fit = y_train[fit_idx]
    print(f"Train rows: {len(y_train):,}; model fit: {len(X_fit):,}; untouched test: {len(X_test):,}")
    print(f"Parameters: {BASELINE_PARAMS}")

    model = LogisticRegression(**BASELINE_PARAMS)
    fit_started = time.time()
    model.fit(X_fit, y_fit)
    fit_seconds = time.time() - fit_started
    metrics, pred = evaluate(model, X_test, y_test)
    train_f1 = f1_score(y_fit, model.predict(X_fit), average="macro", zero_division=0)

    row = {"Model": "Baseline", "Accuracy": metrics["accuracy"],
           "Precision": metrics["precision_macro"], "Recall": metrics["recall_macro"],
           "F1": metrics["f1_macro"], "F1 weighted": metrics["f1_weighted"],
           "ROC AUC": metrics["roc_auc_macro"], "train F1": train_f1,
           "fit seconds": fit_seconds}
    pd.DataFrame([row]).round(4).to_csv(RESULT_DIR / "lr_results_summary.csv", index=False)

    report = classification_report(y_test, pred, labels=LABELS, target_names=NAMES,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.loc[NAMES, ["precision", "recall", "f1-score", "support"]]
    per_class["support"] = per_class["support"].astype(int)
    per_class = per_class.rename(columns={"precision": "Precision", "recall": "Recall",
                                          "f1-score": "F1", "support": "Rows"})
    pd.concat({"Baseline": per_class}).to_csv(RESULT_DIR / "lr_per_class.csv")
    pd.DataFrame(confusion_matrix(y_test, pred, labels=LABELS),
                 index=NAMES, columns=NAMES).to_csv(RESULT_DIR / "lr_confusion.csv")
    joblib.dump(model, RESULT_DIR / "lr_baseline.joblib", compress=3)

    full_report = classification_report(y_test, pred, labels=LABELS, target_names=NAMES,
                                        digits=4, zero_division=0)
    text = ("Multinomial logistic regression baseline\n\n"
            "Ordinary linear regression is unsuitable because accident_severity is a three-class label.\n"
            f"Training rows: {len(X_fit):,} of {len(X_train):,} (stratified sample)\n"
            f"Test rows: {len(X_test):,} (untouched)\nParameters: {BASELINE_PARAMS}\n\n"
            f"Metrics: {metrics}\nTrain macro F1: {train_f1:.4f}\n"
            f"Fit seconds: {fit_seconds:.1f}\n\nClassification report\n{full_report}"
            f"\nTotal seconds: {time.time() - started:.1f}\n")
    (RESULT_DIR / "lr_report.txt").write_text(text, encoding="utf-8")
    print(pd.DataFrame([row]).round(4).to_string(index=False))
    print(f"Saved model and results to {RESULT_DIR}")


if __name__ == "__main__":
    main()
