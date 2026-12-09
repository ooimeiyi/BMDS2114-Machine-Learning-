
"""Logistic Regression: Baseline, Tuned and Fine-tuned models."""

import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc, ConfusionMatrixDisplay
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
)

from preprocessing import load_split, TARGET_NAMES


# SETTINGS
SAMPLE_SIZE = 100_000
MAX_ITER = 300
TOL = 1e-2
BATCH_SIZE = 100_000
CV_FOLDS = 3
MIN_GAIN = 0.0005
THRESHOLD_GRID = np.round(np.arange(0.20, 0.61, 0.025), 3)
OUT = Path("results/logistic_regression")

CLASSES = np.array([0, 1, 2])
PARAM_GRID = {
    "C": [0.1, 1.0, 3.0],
    "class_weight": [None, "balanced"]
}


# MODEL
def create_model(C=1.0, class_weight=None):
    return LogisticRegression(
        solver="saga", l1_ratio=0, C=C,
        class_weight=class_weight,
        max_iter=MAX_ITER, tol=TOL, random_state=42
    )


def decide(prob, minor=None, major=None):
    if minor is None or major is None:
        return prob.argmax(axis=1).astype(np.int8)

    major_mask = prob[:, 2] >= major
    minor_mask = (~major_mask) & (prob[:, 1] >= minor)

    return np.where(major_mask, 2,
                    np.where(minor_mask, 1, 0)).astype(np.int8)


def probabilities(model, X):
    result = np.empty((len(X), 3), dtype=np.float32)

    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        batch = X.iloc[start:end] if hasattr(X, "iloc") else X[start:end]
        result[start:end] = model.predict_proba(batch)

    return result


# METRICS
def metrics(y, pred, prob):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y, pred, average="weighted", zero_division=0),
        "ROC AUC": roc_auc_score(
            y, prob, labels=CLASSES, multi_class="ovr", average="macro"
        )
    }


def objective(y, pred):
    m = metrics(y, pred, None) if False else None

    cm = confusion_matrix(y, pred, labels=CLASSES)
    tp = np.diag(cm).astype(float)

    precision = np.divide(
        tp, cm.sum(axis=0),
        out=np.zeros(3), where=cm.sum(axis=0) > 0
    )
    recall = np.divide(
        tp, cm.sum(axis=1),
        out=np.zeros(3), where=cm.sum(axis=1) > 0
    )
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(3), where=(precision + recall) > 0
    )

    return np.mean([
        accuracy_score(y, pred),
        precision.mean(),
        recall.mean(),
        f1.mean()
    ])


def format_params(params):
    formatted = {}
    for key, value in params.items():
        if isinstance(value, (float, np.floating)):
            formatted[key] = f"{value:.4f}"
        else:
            formatted[key] = value
    return formatted


# TUNING
def scorer(model, X, y):
    return objective(y, model.predict(X))


def grid_search(X, y, grid):
    search = GridSearchCV(
        create_model(), grid, scoring=scorer,
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=1, refit=False
    )
    search.fit(X, y)

    print(pd.DataFrame(search.cv_results_)[
        ["param_C", "param_class_weight", "mean_test_score"]
    ].round(4).to_string(index=False))

    return search.best_params_


def prepare_sample(X_train, y_train):
    idx, _ = train_test_split(
        np.arange(len(y_train)),
        train_size=min(SAMPLE_SIZE, len(y_train)),
        stratify=y_train, random_state=42
    )

    X_sample = X_train.iloc[idx] if hasattr(X_train, "iloc") else X_train[idx]
    y_sample = y_train[idx]

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_sample, y_sample, test_size=0.2,
        stratify=y_sample, random_state=42
    )

    return X_sample, y_sample, X_fit, y_fit


# THRESHOLD SEARCH
def search_thresholds(prob, y):
    base = objective(y, decide(prob))
    best_score, best_pair = base, (None, None)

    for major in THRESHOLD_GRID:
        for minor in THRESHOLD_GRID:
            score = objective(y, decide(prob, minor, major))

            if score > best_score:
                best_score = score
                best_pair = (float(minor), float(major))

    if best_score < base + MIN_GAIN:
        return None, None

    return best_pair


def find_thresholds(params, X_sample, y_sample):
    print("\nSearching probability thresholds...")

    prob = cross_val_predict(
        create_model(**params), X_sample, y_sample,
        cv=StratifiedKFold(5, shuffle=True, random_state=42),
        method="predict_proba", n_jobs=1
    )

    minor, major = search_thresholds(prob, y_sample)

    if minor is None:
        print("No useful threshold improvement. Using argmax.")
    else:
        print(f"Minor threshold: {minor:.4f}")
        print(f"Major threshold: {major:.4f}")

    del prob
    gc.collect()
    return minor, major


# FULL-DATA TRAINING AND TESTING
def train_evaluate(name, params, X_train, y_train, X_test, y_test,
                   minor=None, major=None):
    print(f"\nTraining {name} using ALL {len(y_train):,} training rows...")

    model = create_model(**params)
    start = time.time()
    model.fit(X_train, y_train)

    print(f"Training time: {(time.time() - start) / 60:.4f} minutes")
    print(f"Evaluating {name} on ALL {len(y_test):,} test rows...")

    prob = probabilities(model, X_test)
    pred = decide(prob, minor, major)

    result = {
        "Model": name,
        **metrics(y_test, pred, prob)
    }

    print(pd.Series(result).to_string(float_format=lambda x: f"{x:.4f}"))

    return model, result, pred, prob


# SAVE RESULTS
def save_results(model, comparison, y_test, pred, prob,
                 params, minor, major, X_train):
    OUT.mkdir(parents=True, exist_ok=True)
    names = [TARGET_NAMES[i] for i in CLASSES]

    # Save fine-tuned model for UI
    joblib.dump(model, OUT / "logistic_regression_model.joblib", compress=3)

    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    comparison.to_csv(OUT / "lr_results_summary.csv", index=False)

    pd.DataFrame([metrics(y_test, pred, prob)]).to_csv(
        OUT / "test_metrics.csv", index=False
    )

    cm = confusion_matrix(y_test, pred, labels=CLASSES)
    pd.DataFrame(
        cm,
        index=[f"Actual_{n}" for n in names],
        columns=[f"Predicted_{n}" for n in names]
    ).to_csv(OUT / "confusion_matrix.csv")

    report = classification_report(
        y_test, pred, labels=CLASSES,
        target_names=names, zero_division=0, digits=4
    )
    (OUT / "classification_report.txt").write_text(report, encoding="utf-8")

    pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": np.mean(np.abs(model.coef_), axis=0)
    }).sort_values("Importance", ascending=False).to_csv(
        OUT / "feature_importance.csv", index=False
    )

    with open(OUT / "best_parameters.json", "w") as f:
        json.dump({
            "best_parameters": params,
            "minor_threshold": minor,
            "major_threshold": major
        }, f, indent=4)

    # Confusion matrix chart
    figure, axis = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred,
        labels=CLASSES,
        display_labels=names,
        values_format=",d",
        cmap="Blues",
        ax=axis,
        colorbar=True
    )

    axis.set_title("Logistic Regression - Confusion Matrix")

    figure.tight_layout()
    figure.savefig(OUT / "confusion_matrix.png", dpi=200)
    plt.close(figure)

    # ROC curve
    y_bin = label_binarize(y_test, classes=CLASSES)
    plt.figure(figsize=(8, 6))

    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], prob[:, i])
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.4f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Logistic Regression - ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "roc_curve.png", dpi=300)
    plt.close()

    print("\nAll results saved to:", OUT)


# MAIN
def main():
    print("\n[1/5] Loading full dataset...")
    X_train, X_test, y_train, y_test = load_split()
    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()

    print(f"Train: {len(y_train):,} | Test: {len(y_test):,}")

    print("\n[2/5] Preparing sample for parameter tuning...")
    X_sample, y_sample, X_fit, y_fit = prepare_sample(X_train, y_train)

    print("\nFinding tuned parameters...")
    tuned_params = grid_search(X_fit, y_fit, PARAM_GRID)
    print("Tuned parameters:", format_params(tuned_params))

    print("\nFine-tuning parameters...")
    C = tuned_params["C"]
    fine_grid = {
        "C": sorted({C / 2, C, C * 2}),
        "class_weight": [tuned_params["class_weight"]]
    }
    fine_params = grid_search(X_fit, y_fit, fine_grid)
    print("Fine-tuned parameters:", format_params(fine_params))

    print("\n[3/5] Searching thresholds...")
    minor, major = find_thresholds(fine_params, X_sample, y_sample)

    # Release tuning sample before full-data model training
    del X_sample, y_sample, X_fit, y_fit
    gc.collect()

    print("\n[4/5] Training and comparing all models on full data...")
    results = []

    baseline, row, _, _ = train_evaluate(
        "Baseline", {}, X_train, y_train, X_test, y_test
    )
    results.append(row)
    del baseline
    gc.collect()

    tuned, row, _, _ = train_evaluate(
        "Tuned", tuned_params, X_train, y_train, X_test, y_test
    )
    results.append(row)
    del tuned
    gc.collect()

    fine, row, pred, prob = train_evaluate(
    "Fine-tuned", fine_params, X_train, y_train,
    X_test, y_test, minor, major
    )
    results.append(row)

    comparison = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n[5/5] Saving fine-tuned model and results...")
    print("\nFinal Classification Report:")
    print(classification_report(
        y_test, pred, labels=CLASSES,
        target_names=[TARGET_NAMES[i] for i in CLASSES],
        zero_division=0, digits=4
    ))

    save_results(
        fine, comparison, y_test, pred, prob,
        fine_params, minor, major, X_train
    )

    print("\nLogistic Regression completed!")


if __name__ == "__main__":
    main()
