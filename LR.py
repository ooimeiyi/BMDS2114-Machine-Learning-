
"""Train and compare original and fine-tuned Logistic Regression."""

import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix,
    precision_recall_curve
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from preprocessing import TARGET_NAMES, load_split

# Configuration
HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "logistic_regression"
RANDOM_STATE = 42
TUNE_ROWS = 100_000
CV_FOLDS = 3

LABELS = np.array([0, 1, 2])
NAMES = [TARGET_NAMES[int(i)] for i in LABELS]

BASELINE_PARAMS = {"C": 1.0, "class_weight": None}
CANDIDATES = [
    {"C": 0.1, "class_weight": None},
    {"C": 0.5, "class_weight": None},
    {"C": 1.0, "class_weight": None},
    {"C": 3.0, "class_weight": None},
]

def make_model(params):
    return LogisticRegression(
        solver="saga",
        max_iter=60,
        tol=1e-3,
        random_state=RANDOM_STATE,
        **params
    )

def weights(y):
    counts = np.bincount(y, minlength=3)
    if np.any(counts == 0):
        raise ValueError("All three classes must exist.")
    return len(y) / (3 * counts)[y]

def sample_rows(y, n):
    if n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(
        np.arange(len(y)), train_size=n, stratify=y,
        random_state=RANDOM_STATE
    )
    return np.sort(idx)

def metrics(y, pred, prob):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "F1": f1_score(y, pred, average="macro", zero_division=0),
        "F1 weighted": f1_score(y, pred, average="weighted", zero_division=0),
        "ROC AUC": roc_auc_score(
            y, prob, labels=LABELS, multi_class="ovr", average="macro"
        ),
    }

def major_threshold(y, prob):
    p, r, thresholds = precision_recall_curve(
        (y == 2).astype(int), prob[:, 2]
    )
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    best = np.argmax(f1)
    return float(thresholds[best]), float(f1[best])

def predict(prob, threshold=None):
    pred = LABELS[prob.argmax(axis=1)]
    if threshold is not None:
        below = prob[:, 2] < threshold
        pred[below] = LABELS[
            np.argmax(prob[below][:, :2], axis=1)
        ]
    return pred

def cv_score(X, y, params, cv):
    scores = []
    for train_idx, val_idx in cv.split(X, y):
        model = make_model(params)
        model.fit(
            X.iloc[train_idx], y[train_idx],
            sample_weight=weights(y[train_idx])
        )
        pred = model.predict(X.iloc[val_idx])
        scores.append(f1_score(
            y[val_idx], pred, average="macro", zero_division=0
        ))
        del model
        gc.collect()
    return float(np.mean(scores))

def evaluate(model, X, y, threshold=None):
    prob = model.predict_proba(X)
    pred = predict(prob, threshold)
    result = metrics(y, pred, prob)
    report = classification_report(
        y, pred, labels=LABELS, target_names=NAMES,
        output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame(report).T.loc[
        NAMES, ["precision", "recall", "f1-score", "support"]
    ]
    per_class.columns = ["Precision", "Recall", "F1", "Rows"]
    return result, pred, per_class

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()

    X_train, X_test, y_train, y_test = load_split()
    y_train = y_train.to_numpy(dtype=int)
    y_test = y_test.to_numpy(dtype=int)

    idx = sample_rows(y_train, min(TUNE_ROWS, len(y_train)))
    X_tune = X_train.iloc[idx].reset_index(drop=True)
    y_tune = y_train[idx]

    print(f"Training: {len(y_train):,} | Tuning: {len(y_tune):,} "
          f"| Test: {len(y_test):,} | Features: {X_train.shape[1]}")

    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    # Baseline CV
    print("\n[1/4] Baseline CV...")
    baseline_cv = cv_score(X_tune, y_tune, BASELINE_PARAMS, cv)

    # Parameter tuning
    print("\n[2/4] Parameter tuning...")
    candidates = []
    for params in CANDIDATES:
        score = cv_score(X_tune, y_tune, params, cv)
        candidates.append({"params": params, "score": score})
        print(f"{params} | Macro F1: {score:.4f}")

    best = max(candidates, key=lambda x: x["score"])
    best_params, fine_cv = best["params"], best["score"]
    print("Best parameters:", best_params)

    # Major threshold calibration using training validation data
    print("\n[3/4] Major threshold tuning...")
    fit_idx, val_idx = train_test_split(
        np.arange(len(y_tune)), test_size=0.2,
        stratify=y_tune, random_state=RANDOM_STATE
    )
    temp = make_model(best_params)
    temp.fit(
        X_tune.iloc[fit_idx], y_tune[fit_idx],
        sample_weight=weights(y_tune[fit_idx])
    )
    threshold, val_f1 = major_threshold(
        y_tune[val_idx], temp.predict_proba(X_tune.iloc[val_idx])
    )
    print(f"Major threshold: {threshold:.4f} | Validation F1: {val_f1:.4f}")

    del temp, X_tune, y_tune, idx
    gc.collect()

    # Train both models on the full training split
    print("\n[4/4] Training on full training data...")
    baseline = make_model(BASELINE_PARAMS)
    baseline.fit(X_train, y_train, sample_weight=weights(y_train))

    fine = make_model(best_params)
    fine.fit(X_train, y_train, sample_weight=weights(y_train))

    # Final test evaluation
    rows, tables, predictions = [], {}, {}
    for name, model, cv_value, cutoff in [
        ("Baseline", baseline, baseline_cv, None),
        ("Fine-tuned", fine, fine_cv, threshold)
    ]:
        result, pred, per_class = evaluate(model, X_test, y_test, cutoff)
        rows.append({"Model": name, **result, "CV F1": cv_value})
        tables[name] = per_class
        predictions[name] = pred

    summary = pd.DataFrame(rows)
    print("\nLogistic Regression Results:")
    print(summary.round(4).to_string(index=False))

    # Save models and results
    joblib.dump(baseline, RESULT_DIR / "lr_original.joblib", compress=3)
    joblib.dump(fine, RESULT_DIR / "lr_fine_tuned.joblib", compress=3)
    summary.to_csv(RESULT_DIR / "lr_results_summary.csv", index=False)
    pd.concat(tables, names=["Model", "Class"]).to_csv(
        RESULT_DIR / "lr_per_class.csv"
    )

    for name, pred in predictions.items():
        pd.DataFrame(
            confusion_matrix(y_test, pred, labels=LABELS),
            index=NAMES, columns=NAMES
        ).to_csv(RESULT_DIR / f"lr_confusion_{name.lower()}.csv")

    pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": np.mean(np.abs(fine.coef_), axis=0)
    }).sort_values("Importance", ascending=False).to_csv(
        RESULT_DIR / "lr_feature_importance.csv", index=False
    )

    pd.DataFrame(fine.coef_, index=NAMES, columns=X_train.columns).to_csv(
        RESULT_DIR / "lr_feature_coefficients.csv"
    )

    (RESULT_DIR / "lr_best_params.json").write_text(
        json.dumps(best_params, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "lr_major_threshold.json").write_text(
        json.dumps({
            "threshold": threshold,
            "validation_major_f1": val_f1
        }, indent=2), encoding="utf-8"
    )
    (RESULT_DIR / "lr_final_report.txt").write_text(
        "Logistic Regression Results\n\n"
        f"Best parameters: {best_params}\n"
        f"Major threshold: {threshold:.4f}\n"
        f"Validation Major F1: {val_f1:.4f}\n"
        f"Runtime: {(time.time() - start) / 60:.1f} min\n\n"
        + summary.round(4).to_string(index=False),
        encoding="utf-8"
    )

    print(f"\nResults saved to: {RESULT_DIR}")
    print(f"Total runtime: {(time.time() - start) / 60:.1f} min")

if __name__ == "__main__":
    main()