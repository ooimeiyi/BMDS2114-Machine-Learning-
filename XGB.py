"""Train and compare original and fine-tuned XGBoost models."""
from __future__ import annotations

import time
import warnings
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from xgboost import XGBClassifier

from preprocessing import TARGET_NAMES, load_split

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "xgboost_final"
RANDOM_STATE = 42
TUNE_ROWS = 1_000_000  # stratified sample from the processed training split
CV_FOLDS = 3
N_ITER = 20
LABELS = np.array([0, 1, 2])
NAMES = [TARGET_NAMES[int(i)] for i in LABELS]
SCORING = "f1_macro"
BASELINE_PARAMS = {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05,
                   "min_child_weight": 3, "subsample": 0.8,
                   "colsample_bytree": 0.8, "reg_lambda": 2.0}
PARAM_DISTRIBUTIONS = {
    # Keep the search modest to reduce overfitting to the CV folds.
    "n_estimators": [150, 200, 250, 300, 350], "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.08, 0.1],
    "min_child_weight": [3, 5, 10, 15], "subsample": [0.7, 0.8, 0.9],
    "colsample_bytree": [0.65, 0.8, 0.95], "gamma": [0, 0.1, 0.3, 0.7],
    "reg_alpha": [0, 0.01, 0.1], "reg_lambda": [1.0, 2.0, 5.0, 10.0],
}


def xgb_classifier(params):
    return XGBClassifier(objective="multi:softprob", num_class=3,
                         eval_metric="mlogloss", tree_method="hist",
                         random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **params)


def balanced_sample_weights(y):
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=len(LABELS))
    if np.any(counts == 0):
        raise ValueError("All three classes must exist in the training labels.")
    return (len(y) / (len(LABELS) * counts))[y]


def stratified_rows(y, n):
    if n >= len(y):
        return np.arange(len(y))
    selected, _ = train_test_split(np.arange(len(y)), train_size=n,
                                   stratify=y, random_state=RANDOM_STATE)
    return np.sort(selected)


def score(y, probabilities, predictions=None):
    if predictions is None:
        predictions = LABELS[probabilities.argmax(axis=1)]
    metrics = {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, average="macro", zero_division=0),
        "Recall": recall_score(y, predictions, average="macro", zero_division=0),
        "F1": f1_score(y, predictions, average="macro", zero_division=0),
        "F1 weighted": f1_score(y, predictions, average="weighted", zero_division=0),
        "ROC AUC": roc_auc_score(y, probabilities, labels=LABELS,
                                  multi_class="ovr", average="macro"),
    }
    report = classification_report(y, predictions, labels=LABELS, target_names=NAMES,
                                   output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report).T.loc[NAMES, ["precision", "recall", "f1-score", "support"]]
    per_class["support"] = per_class["support"].astype(int)
    per_class = per_class.rename(columns={"precision": "Precision", "recall": "Recall",
                                           "f1-score": "F1", "support": "Rows"})
    return metrics, predictions, per_class


def choose_major_threshold(y, probabilities):
    """Choose the Major one-vs-rest cutoff that maximizes validation F1."""
    major_col = int(np.where(LABELS == 2)[0][0])
    precision, recall, thresholds = precision_recall_curve(
        (np.asarray(y) == 2).astype(int), probabilities[:, major_col])
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])


def apply_major_threshold(probabilities, threshold):
    """Predict Major when p(Major) >= threshold; otherwise pick the best non-Major class."""
    major_col = int(np.where(LABELS == 2)[0][0])
    other_cols = np.where(LABELS != 2)[0]
    pred = LABELS[other_cols[np.argmax(probabilities[:, other_cols], axis=1)]]
    pred[probabilities[:, major_col] >= threshold] = 2
    return pred


def safe_name(name):
    return (name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            .replace("+", "plus").replace("-", "_"))


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    X_train, X_test, y_train, y_test = load_split()
    y_train, y_test = y_train.to_numpy(dtype=int), y_test.to_numpy(dtype=int)

    # Baseline and tuning both use only the preprocessed training split. The held-out
    # test split is used once for the final, side-by-side evaluation.
    tune_idx = stratified_rows(y_train, min(TUNE_ROWS, len(y_train)))
    X_tune, y_tune = X_train.iloc[tune_idx].reset_index(drop=True), y_train[tune_idx]
    print(f"Training rows: {len(y_train):,}; fine-tuning rows: {len(y_tune):,}; "
          f"test rows: {len(y_test):,}")

    weights = balanced_sample_weights(y_tune)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    baseline_cv = float(cross_val_score(
        xgb_classifier(BASELINE_PARAMS), X_tune, y_tune, cv=cv, scoring=SCORING,
        n_jobs=1, params={"sample_weight": weights}).mean())
    search = RandomizedSearchCV(
        xgb_classifier({}), PARAM_DISTRIBUTIONS, n_iter=N_ITER, cv=cv,
        scoring=SCORING, refit=False, random_state=RANDOM_STATE,
        n_jobs=1, verbose=1,
    ).fit(X_tune, y_tune, sample_weight=weights)
    best_params = dict(search.best_params_)
    fine_cv = float(search.best_score_)

    # Sanity check: score best_params with the exact same CV call used for the baseline.
    check_cv = float(cross_val_score(
        xgb_classifier(best_params), X_tune, y_tune, cv=cv, scoring=SCORING,
        n_jobs=1, params={"sample_weight": weights}).mean())
    print(f"Search CV F1: {fine_cv:.4f} | best_params re-scored with baseline method: {check_cv:.4f}")

    # Calibrate the Major cutoff using a validation holdout from the training sample.
    fit_idx, val_idx = train_test_split(np.arange(len(y_tune)), test_size=0.2,
                                         stratify=y_tune, random_state=RANDOM_STATE)
    threshold_model = xgb_classifier(best_params).fit(
        X_tune.iloc[fit_idx], y_tune[fit_idx],
        sample_weight=balanced_sample_weights(y_tune[fit_idx]))
    major_threshold, validation_major_f1 = choose_major_threshold(
        y_tune[val_idx], threshold_model.predict_proba(X_tune.iloc[val_idx]))

    baseline = xgb_classifier(BASELINE_PARAMS).fit(
        X_train, y_train, sample_weight=balanced_sample_weights(y_train))
    fine_tuned = xgb_classifier(best_params).fit(
        X_train, y_train, sample_weight=balanced_sample_weights(y_train))
    joblib.dump(baseline, RESULT_DIR / "xgb_original.joblib", compress=3)
    joblib.dump(fine_tuned, RESULT_DIR / "xgb_fine_tuned.joblib", compress=3)

    rows, class_tables, predictions = [], {}, {}
    base_probs = baseline.predict_proba(X_test)
    fine_probs = fine_tuned.predict_proba(X_test)
    thr_pred = apply_major_threshold(fine_probs, major_threshold)
    for name, probs, pred, cv_score in [
        ("Baseline", base_probs, None, baseline_cv),
        ("Fine-tuned (argmax)", fine_probs, None, fine_cv),
        ("Fine-tuned + threshold", fine_probs, thr_pred, fine_cv),
    ]:
        metrics, pred, per_class = score(y_test, probs, pred)
        rows.append({"Model": name, **metrics, "CV F1": cv_score})
        class_tables[name] = per_class
        predictions[name] = pred

    summary = pd.DataFrame(rows)
    summary.to_csv(RESULT_DIR / "xgb_results_summary.csv", index=False)
    (RESULT_DIR / "xgb_major_threshold.json").write_text(json.dumps({
        "threshold": major_threshold, "validation_major_f1": validation_major_f1,
        "search_cv_f1": fine_cv, "rescored_cv_f1": check_cv,
        "objective": "maximize Major one-vs-rest F1 on a training validation holdout"
    }, indent=2), encoding="utf-8")
    pd.concat(class_tables, names=["Stage", "Class"]).to_csv(RESULT_DIR / "xgb_per_class.csv")
    for name, pred in predictions.items():
        pd.DataFrame(confusion_matrix(y_test, pred, labels=LABELS),
                     index=NAMES, columns=NAMES).to_csv(
                         RESULT_DIR / f"xgb_confusion_{safe_name(name)}.csv")
    (RESULT_DIR / "xgb_final_report.txt").write_text(
        "Original XGBoost vs fine-tuned XGBoost\n"
        f"Fine-tuning used {len(y_tune):,} stratified rows from the training split.\n"
        f"The best settings from cross-validation were used for the fine-tuned model.\n"
        f"Selected fine-tuned parameters: {best_params!r}\n\n"
        f"Fine-tuned Major threshold: {major_threshold:.6f} (validation Major F1: {validation_major_f1:.4f})\n"
        "Note: 'Fine-tuned + threshold' uses the Major threshold; the other rows use argmax.\n"
        "CV F1 is computed with argmax, so it is not directly comparable to the threshold row.\n\n"
        + summary.round(4).to_string(index=False)
        + f"\n\nTotal run time: {(time.time() - started) / 60:.1f} min\n",
        encoding="utf-8")
    print("\nOriginal XGB and fine-tuned XGB results:")
    print(summary.round(4).to_string(index=False))
    print("\nBest Parameters:")
    print(json.dumps(best_params, indent=2, sort_keys=True))
    print(f"\nMajor Threshold: {major_threshold:.4f}")
    print(f"Validation Major F1: {validation_major_f1:.4f}")
    print("\nFINE-TUNED MODEL (+ THRESHOLD) TEST CLASSIFICATION REPORT")
    print(classification_report(
        y_test, predictions["Fine-tuned + threshold"], labels=LABELS,
        target_names=NAMES, zero_division=0
    ))
    print(f"Saved both models and results to {RESULT_DIR}")


if __name__ == "__main__":
    main()