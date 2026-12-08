"""Train and evaluate a K-nearest-neighbors baseline.

The exact neighbor search is expensive on this 10-million-row dataset, so the
model fits a deterministic stratified training sample and scores a deterministic
stratified sample of the untouched test split. Inputs come from preprocessing.py,
which standardizes numeric columns and one-hot encodes categorical columns.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing import NOMINAL, TARGET_NAMES, load_split

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "knn"
RANDOM_STATE = 42
FIT_ROWS = 25_000
EVAL_ROWS = None
PREDICT_BATCH_ROWS = 250
N_NEIGHBORS = 15
IMPORTANCE_ROWS = 2_000
IMPORTANCE_REPEATS = 3
LABELS = [0, 1, 2]
NAMES = [TARGET_NAMES[i] for i in LABELS]


def stratified_rows(y, n):
    """Return sorted row positions for a reproducible stratified sample."""
    y = np.asarray(y)
    if n is None or n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n,
                              stratify=y, random_state=RANDOM_STATE)
    return np.sort(idx)


def predict_in_batches(model, X):
    """Predict probabilities in small batches to cap the distance-matrix memory."""
    parts = []
    for start in range(0, len(X), PREDICT_BATCH_ROWS):
        batch = X.iloc[start:start + PREDICT_BATCH_ROWS]
        parts.append(model.predict_proba(batch))
    probs = np.vstack(parts)
    return model.classes_[probs.argmax(axis=1)], probs


def save_permutation_importance(model, X_eval, y_eval):
    """Save grouped permutation importance as macro-F1 decrease."""
    sample_idx = stratified_rows(y_eval, min(IMPORTANCE_ROWS, len(y_eval)))
    X_sample = X_eval.iloc[sample_idx].reset_index(drop=True)
    y_sample = np.asarray(y_eval)[sample_idx]
    baseline_f1 = f1_score(
        y_sample, model.predict(X_sample), average="macro", zero_division=0
    )

    feature_groups = {}
    for column in X_sample.columns:
        column = str(column)
        group = next(
            (name for name in NOMINAL if column.startswith(name + "_")),
            None,
        )
        if group is None and column.endswith(("_sin", "_cos")):
            group = column.rsplit("_", 1)[0]
        feature_groups.setdefault(group or column, []).append(column)

    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for feature, columns in feature_groups.items():
        drops = []
        for _ in range(IMPORTANCE_REPEATS):
            shuffled_rows = rng.permutation(len(X_sample))
            shuffled = X_sample.copy()
            shuffled.loc[:, columns] = X_sample.iloc[shuffled_rows][columns].to_numpy()
            shuffled_f1 = f1_score(
                y_sample, model.predict(shuffled), average="macro", zero_division=0
            )
            drops.append(baseline_f1 - shuffled_f1)
        rows.append({
            "Feature": feature,
            "Importance": max(0.0, float(np.mean(drops))),
        })

    importance = pd.DataFrame(rows).sort_values("Importance", ascending=False)
    importance.to_csv(RESULT_DIR / "knn_feature_importance.csv", index=False)
    return importance


def build_class_metrics_with_accuracy(per_class, confusion, metrics):
    """Add one-vs-rest class accuracy and macro/overall rows to KNN metrics."""
    total = int(confusion.sum())
    rows = []
    class_accuracies = []
    for index, class_name in enumerate(NAMES):
        true_positive = int(confusion[index, index])
        false_negative = int(confusion[index, :].sum() - true_positive)
        false_positive = int(confusion[:, index].sum() - true_positive)
        true_negative = total - true_positive - false_negative - false_positive
        class_accuracy = (true_positive + true_negative) / total
        class_accuracies.append(class_accuracy)
        values = per_class.loc[class_name]
        rows.append({
            "Model": "KNN (Baseline)",
            "Class / Average": class_name,
            "Accuracy": class_accuracy,
            "Precision": values["Precision"],
            "Recall": values["Recall"],
            "F1-score": values["F1"],
            "Records": int(values["Rows"]),
        })

    rows.append({
        "Model": "KNN (Baseline)",
        "Class / Average": "Macro Average",
        "Accuracy": float(np.mean(class_accuracies)),
        "Precision": float(per_class["Precision"].mean()),
        "Recall": float(per_class["Recall"].mean()),
        "F1-score": float(per_class["F1"].mean()),
        "Records": total,
    })
    rows.append({
        "Model": "KNN (Baseline)",
        "Class / Average": "Overall test metrics",
        "Accuracy": float(metrics["accuracy"]),
        "Precision": float(metrics["precision_macro"]),
        "Recall": float(metrics["recall_macro"]),
        "F1-score": float(metrics["f1_macro"]),
        "Records": total,
    })
    return pd.DataFrame(rows)


def save_model_plots(y_true, predictions, probabilities):
    """Save the confusion matrix and one-vs-rest multi-class ROC curve."""
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, predictions, labels=LABELS, display_labels=NAMES,
        values_format=",d", cmap="Blues", ax=axis, colorbar=True,
    )
    axis.set_title("KNN - Confusion Matrix")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "confusion_matrix.png", dpi=200)
    plt.close(figure)

    y_binary = label_binarize(y_true, classes=LABELS)
    figure, axis = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], probabilities[:, i])
        axis.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    axis.plot([0, 1], [0, 1], "k--", label="Random Guess")
    axis.set(
        xlim=(0, 1), ylim=(0, 1.02),
        xlabel="False Positive Rate", ylabel="True Positive Rate",
        title="KNN - Multi-class ROC Curve",
    )
    axis.grid(alpha=0.3)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "roc_curve.png", dpi=200)
    plt.close(figure)



def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    X_train, X_test, y_train, y_test = load_split()
    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()

    fit_idx = stratified_rows(y_train, FIT_ROWS)
    eval_idx = stratified_rows(y_test, EVAL_ROWS)
    X_fit = X_train.iloc[fit_idx].reset_index(drop=True)
    y_fit = y_train[fit_idx]
    X_eval = X_test.iloc[eval_idx].reset_index(drop=True)
    y_eval = y_test[eval_idx]
    print(f"Training sample: {len(X_fit):,} of {len(X_train):,} rows; "
          f"test evaluation sample: {len(X_eval):,} of {len(X_test):,} rows")

    model = KNeighborsClassifier(n_neighbors=N_NEIGHBORS, weights="distance",
                                 algorithm="brute", metric="euclidean", n_jobs=-1)
    fit_start = time.time()
    model.fit(X_fit, y_fit)
    fit_seconds = time.time() - fit_start

    predict_start = time.time()
    pred, probs = predict_in_batches(model, X_eval)
    predict_seconds = time.time() - predict_start
    metrics = {
        "accuracy": accuracy_score(y_eval, pred),
        "precision_macro": precision_score(y_eval, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_eval, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_eval, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_eval, pred, average="weighted", zero_division=0),
        "roc_auc_macro": roc_auc_score(y_eval, probs, multi_class="ovr", average="macro"),
    }

    row = {"Model": "Baseline", "Accuracy": metrics["accuracy"],
           "Precision": metrics["precision_macro"], "Recall": metrics["recall_macro"],
           "F1": metrics["f1_macro"], "F1 weighted": metrics["f1_weighted"],
           "ROC AUC": metrics["roc_auc_macro"], "Training rows": len(X_fit),
           "Evaluation rows": len(X_eval), "fit seconds": fit_seconds,
           "prediction seconds": predict_seconds}
    pd.DataFrame([row]).round(4).to_csv(RESULT_DIR / "knn_results_summary.csv", index=False)

    report = classification_report(y_eval, pred, labels=LABELS, target_names=NAMES,
                                   digits=4, zero_division=0)
    per_class = pd.DataFrame(classification_report(
        y_eval, pred, labels=LABELS, target_names=NAMES,
        output_dict=True, zero_division=0)).T.loc[NAMES,
        ["precision", "recall", "f1-score", "support"]]
    per_class["support"] = per_class["support"].astype(int)
    per_class = per_class.rename(columns={"precision": "Precision", "recall": "Recall",
                                          "f1-score": "F1", "support": "Rows"})
    pd.concat({"Baseline": per_class}).to_csv(RESULT_DIR / "knn_per_class.csv")
    confusion = confusion_matrix(y_eval, pred, labels=LABELS)
    pd.DataFrame(confusion, index=NAMES, columns=NAMES).to_csv(
        RESULT_DIR / "knn_confusion.csv"
    )
    class_metrics = build_class_metrics_with_accuracy(per_class, confusion, metrics)
    class_metrics.to_csv(RESULT_DIR / "knn_class_metrics_with_accuracy.csv", index=False)
    save_model_plots(y_eval, pred, probs)
    save_permutation_importance(model, X_eval, y_eval)
    joblib.dump(model, RESULT_DIR / "knn_baseline.joblib", compress=3)

    text = ("K-nearest-neighbors baseline evaluation\n\n"
            f"Training rows: {len(X_fit):,} of {len(X_train):,} train rows (stratified sample)\n"
            f"Evaluation rows: {len(X_eval):,} of {len(X_test):,} held-out test rows (stratified sample)\n"
            f"Settings: k={N_NEIGHBORS}, weights=distance, metric=euclidean\n"
            f"Metrics: {metrics}\nFit seconds: {fit_seconds:.1f}\n"
            f"Prediction seconds: {predict_seconds:.1f}\n\nClassification report\n{report}"
            f"\nTotal seconds: {time.time() - started:.1f}\n")
    (RESULT_DIR / "knn_report.txt").write_text(text, encoding="utf-8")
    print(pd.DataFrame([row]).round(4).to_string(index=False))
    print(f"Saved KNN baseline and results to {RESULT_DIR}")


if __name__ == "__main__":
    main()
