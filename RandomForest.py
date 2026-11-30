"""
Random Forest training and optimization for Traffic Accident Severity Prediction.

Place this file in the same folder as preprocessing.py.
Run preprocessing.py first.

TUNE_ROWS controls ONLY the sample used for cross-validation/search.
Both final models are fitted on ALL rows in X_train/y_train.
The test set is kept untouched until final evaluation.
"""

import gc
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
)

from preprocessing import TARGET_NAMES, load_split


# ============================================================
# SETTINGS
# ============================================================

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "random_forest_full"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Sample used only for hyperparameter search and cross-validation.
TUNE_ROWS = 100_000

CV_FOLDS = 3
N_ITER = 20
FINE_ITER = 15
TOLERANCE = 0.005

LABELS = [0, 1, 2]
NAMES = [TARGET_NAMES[i] for i in LABELS]

SCORING = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
    "roc_auc_macro": "roc_auc_ovr",
}

# Initial configuration for comparison (not sklearn's untouched default).
BASELINE_PARAMS = {
    "n_estimators": 100,
    "max_depth": 16,
    "min_samples_split": 20,
    "min_samples_leaf": 10,
    "max_features": "sqrt",
    "class_weight": None,
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def make_model(params):
    return RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **params
    )


def stratified_indices(y, n_rows):
    """Get a stratified sample of row indices."""
    y = np.asarray(y)

    if n_rows is None or n_rows >= len(y):
        return np.arange(len(y))

    selected, _ = train_test_split(
        np.arange(len(y)),
        train_size=n_rows,
        stratify=y,
        random_state=RANDOM_STATE
    )
    return np.sort(selected)


def show_class_distribution(y, title):
    counts = np.bincount(np.asarray(y, dtype=int), minlength=3)
    total = counts.sum()
    print(f"\n{title}")
    for i, name in enumerate(NAMES):
        print(f"{name}: {counts[i]:,} ({counts[i] / total * 100:.2f}%)")


def calculate_metrics(model, X, y):
    """Calculate metrics from predicted class probabilities."""
    probabilities = model.predict_proba(X)
    predictions = model.classes_[np.argmax(probabilities, axis=1)]

    metrics = {
        "accuracy": accuracy_score(y, predictions),
        "precision_macro": precision_score(
            y, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y, predictions, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y, predictions, average="weighted", zero_division=0
        ),
        "roc_auc_macro": roc_auc_score(
            y,
            probabilities,
            labels=LABELS,
            multi_class="ovr",
            average="macro"
        )
    }
    return metrics, predictions


def mean_cv_score(scores):
    return float(np.mean([scores[k] for k in SCORING]))


# ============================================================
# CLASS WEIGHTS AND SEARCH SPACES
# ============================================================

def make_class_weights(power, counts):
    """power=0 means no weights; power=1 approximates balanced weights."""
    if power == 0:
        return None

    if np.any(counts == 0):
        raise ValueError("All three classes must exist in the training set.")

    largest = counts.max()
    return {
        c: float((largest / counts[c]) ** power)
        for c in LABELS
    }


def parameter_space(counts):
    return {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 12, 16, 20, 24],
        "min_samples_split": [5, 10, 20, 40],
        "min_samples_leaf": [5, 10, 20, 40],
        "max_features": ["sqrt", "log2", 0.3, 0.5],
        "class_weight": [
            make_class_weights(p, counts)
            for p in (0, 0.1, 0.25, 0.5)
        ] + ["balanced"]
    }


def nearby_class_weights(current, counts):
    if isinstance(current, str):
        return [current]

    if current is None:
        power = 0.0
    else:
        minority = int(np.argmin(counts))
        ratio = counts.max() / counts[minority]
        if ratio <= 1:
            return [None]
        power = np.log(current[minority]) / np.log(ratio)

    powers = sorted({
        round(max(0.0, power - 0.1), 2),
        round(power, 2),
        round(min(0.75, power + 0.1), 2)
    })
    return [make_class_weights(p, counts) for p in powers]


def fine_parameter_space(params, counts):
    n = int(params["n_estimators"])
    depth = int(params["max_depth"])
    split = int(params["min_samples_split"])
    leaf = int(params["min_samples_leaf"])
    features = params["max_features"]

    if isinstance(features, str):
        feature_values = [features]
    else:
        feature_values = sorted({
            max(0.1, round(float(features) - 0.1, 2)),
            float(features),
            min(1.0, round(float(features) + 0.1, 2))
        })

    return {
        "n_estimators": sorted({max(100, n - 100), n, min(400, n + 100)}),
        "max_depth": sorted({max(4, depth - 4), depth, min(32, depth + 4)}),
        "min_samples_split": sorted({max(2, split // 2), split, split * 2}),
        "min_samples_leaf": sorted({max(2, leaf // 2), leaf, leaf * 2}),
        "max_features": feature_values,
        "class_weight": nearby_class_weights(params["class_weight"], counts)
    }


# ============================================================
# SELECT BEST SEARCH RESULT
# ============================================================

def choose_best(search, baseline_cv):
    """
    Choose the highest average CV score across the five metrics.
    Reject candidates that are more than TOLERANCE below baseline
    on any one of those metrics.
    """
    results = search.cv_results_
    means = {
        metric: np.asarray(results[f"mean_test_{metric}"])
        for metric in SCORING
    }

    valid = np.ones(len(results["params"]), dtype=bool)
    for metric in SCORING:
        valid &= means[metric] >= baseline_cv[metric] - TOLERANCE

    if not valid.any():
        return None, None

    total = sum(means.values())
    best_index = int(np.argmax(np.where(valid, total, -np.inf)))

    best_scores = {
        metric: float(means[metric][best_index])
        for metric in SCORING
    }
    return dict(results["params"][best_index]), best_scores


# ============================================================
# FULL-DATA MODEL FITTING
# ============================================================

def fit_and_test(name, params, X_train, y_train, X_test, y_test,
                 train_check_indices):
    """
    IMPORTANT: model.fit uses the complete X_train and y_train.
    The train_check_indices are used only for a training F1 diagnostic.
    """
    print("\n" + "=" * 65)
    print(f"FITTING {name} ON ALL TRAINING ROWS")
    print("=" * 65)
    print(f"Rows used for fitting: {len(X_train):,}")
    print("Parameters:", params)

    start = time.time()
    model = make_model(params)
    model.fit(X_train, y_train)
    fit_seconds = time.time() - start

    print(f"Fit time: {fit_seconds / 60:.2f} minutes")

    print("Evaluating on the untouched test set...")
    metrics, predictions = calculate_metrics(model, X_test, y_test)

    # A subset is used only to estimate training F1 efficiently.
    train_predictions = model.predict(X_train.iloc[train_check_indices])
    train_f1 = f1_score(
        y_train[train_check_indices],
        train_predictions,
        average="macro",
        zero_division=0
    )

    return {
        "name": name,
        "params": dict(params),
        "model": model,
        "metrics": metrics,
        "predictions": predictions,
        "train_f1": train_f1,
        "fit_seconds": fit_seconds
    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    total_start = time.time()

    print("=" * 70)
    print("TRAFFIC ACCIDENT SEVERITY - RANDOM FOREST OPTIMIZATION")
    print("=" * 70)

    # 1. Load the complete preprocessed train/test datasets.
    print("\nLoading preprocessed datasets...")
    X_train, X_test, y_train, y_test = load_split()

    y_train = y_train.to_numpy(dtype=np.int8)
    y_test = y_test.to_numpy(dtype=np.int8)

    print(f"\nFULL training set: {len(X_train):,} rows")
    print(f"FULL testing set : {len(X_test):,} rows")
    print(f"Number of features: {X_train.shape[1]}")

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing dataset is empty.")

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature columns do not match.")

    class_counts = np.bincount(y_train, minlength=3)
    if np.any(class_counts == 0):
        raise ValueError("One or more classes are missing from training data.")

    show_class_distribution(y_train, "Full training class distribution")
    show_class_distribution(y_test, "Test class distribution")

    # 2. Create a tuning sample from the training set only.
    tune_idx = stratified_indices(y_train, TUNE_ROWS)
    X_tune = X_train.iloc[tune_idx].reset_index(drop=True)
    y_tune = y_train[tune_idx]

    print(f"\nRows used for hyperparameter search: {len(X_tune):,}")
    print(f"Rows reserved for final model fitting: {len(X_train):,}")
    show_class_distribution(y_tune, "Tuning sample class distribution")

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # 3. Baseline cross-validation on the tuning sample.
    print("\n" + "=" * 70)
    print("STEP 1 - BASELINE CROSS-VALIDATION")
    print("=" * 70)

    baseline_cv_raw = cross_validate(
        make_model(BASELINE_PARAMS),
        X_tune,
        y_tune,
        cv=cv,
        scoring=SCORING,
        n_jobs=1,
        verbose=1
    )

    baseline_cv = {
        metric: float(np.mean(baseline_cv_raw[f"test_{metric}"]))
        for metric in SCORING
    }
    print(pd.Series(baseline_cv).round(4).to_string())

    # 4. Randomized search.
    print("\n" + "=" * 70)
    print("STEP 2 - RANDOMIZED SEARCH")
    print("=" * 70)

    random_search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        param_distributions=parameter_space(class_counts),
        n_iter=N_ITER,
        scoring=SCORING,
        refit=False,
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=2,
        error_score="raise"
    )

    random_search.fit(X_tune, y_tune)
    pd.DataFrame(random_search.cv_results_).to_csv(
        RESULT_DIR / "rf_random_search_results.csv", index=False
    )

    random_params, random_cv = choose_best(random_search, baseline_cv)

    if random_params is None or mean_cv_score(random_cv) <= mean_cv_score(baseline_cv):
        print("\nNo qualifying improvement. Keeping baseline parameters.")
        random_params = dict(BASELINE_PARAMS)
        random_cv = dict(baseline_cv)
    else:
        print("\nBest Random Search parameters:")
        print(random_params)

    print("\nRandom Search CV scores:")
    print(pd.Series(random_cv).round(4).to_string())

    del random_search
    gc.collect()

    # 5. Fine-tuning around the selected Random Search parameters.
    print("\n" + "=" * 70)
    print("STEP 3 - FINE-TUNING")
    print("=" * 70)

    fine_search = RandomizedSearchCV(
        estimator=RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        param_distributions=fine_parameter_space(random_params, class_counts),
        n_iter=FINE_ITER,
        scoring=SCORING,
        refit=False,
        cv=cv,
        random_state=RANDOM_STATE + 1,
        n_jobs=1,
        verbose=2,
        error_score="raise"
    )

    fine_search.fit(X_tune, y_tune)
    pd.DataFrame(fine_search.cv_results_).to_csv(
        RESULT_DIR / "rf_fine_tuning_results.csv", index=False
    )

    fine_params, fine_cv = choose_best(fine_search, baseline_cv)

    if fine_params is None or mean_cv_score(fine_cv) <= mean_cv_score(random_cv):
        print("\nFine-tuning did not improve CV score. Keeping Random Search parameters.")
        fine_params = dict(random_params)
        fine_cv = dict(random_cv)
    else:
        print("\nFine-tuning found better parameters.")

    print("\nFinal selected parameters:")
    print(fine_params)
    print("\nFine-tuning CV scores:")
    print(pd.Series(fine_cv).round(4).to_string())

    del fine_search
    gc.collect()

    # 6. Fit both baseline and optimized models on ALL training rows.
    print("\n" + "=" * 70)
    print("STEP 4 - FIT MODELS USING THE COMPLETE TRAINING SET")
    print("=" * 70)

    # Only for calculating a training-score diagnostic.
    # It does NOT restrict the rows used by model.fit().
    train_check_idx = stratified_indices(
        y_train, min(100_000, len(y_train))
    )

    baseline_result = fit_and_test(
        "Baseline Random Forest",
        BASELINE_PARAMS,
        X_train, y_train, X_test, y_test,
        train_check_idx
    )

    optimized_result = fit_and_test(
        "Optimized Random Forest",
        fine_params,
        X_train, y_train, X_test, y_test,
        train_check_idx
    )

    # 7. Test-set comparison.
    print("\n" + "=" * 70)
    print("STEP 5 - FINAL TEST SET COMPARISON")
    print("=" * 70)

    rows = []
    for result in [baseline_result, optimized_result]:
        m = result["metrics"]
        rows.append({
            "Model": result["name"],
            "Accuracy": m["accuracy"],
            "Precision Macro": m["precision_macro"],
            "Recall Macro": m["recall_macro"],
            "F1 Macro": m["f1_macro"],
            "F1 Weighted": m["f1_weighted"],
            "ROC AUC Macro": m["roc_auc_macro"],
            "Train F1 Macro": result["train_f1"],
            "Fit Time (seconds)": result["fit_seconds"]
        })

    results_table = pd.DataFrame(rows)
    print(results_table.round(4).to_string(index=False))
    results_table.to_csv(
        RESULT_DIR / "rf_test_set_comparison.csv", index=False
    )

    # 8. Classification reports for both models.
    for result, filename in [
        (baseline_result, "rf_baseline_classification_report.txt"),
        (optimized_result, "rf_optimized_classification_report.txt")
    ]:
        report = classification_report(
            y_test,
            result["predictions"],
            labels=LABELS,
            target_names=NAMES,
            digits=4,
            zero_division=0
        )
        (RESULT_DIR / filename).write_text(report, encoding="utf-8")
        print(f"\n{result['name']} classification report:\n{report}")

    # 9. Confusion matrices.
    for result, filename in [
        (baseline_result, "rf_baseline_confusion_matrix.csv"),
        (optimized_result, "rf_optimized_confusion_matrix.csv")
    ]:
        matrix = confusion_matrix(
            y_test, result["predictions"], labels=LABELS
        )
        pd.DataFrame(
            matrix, index=NAMES, columns=NAMES
        ).to_csv(RESULT_DIR / filename)

    # 10. Feature importance from the optimized model.
    importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": optimized_result["model"].feature_importances_
    }).sort_values("Importance", ascending=False)

    importance.to_csv(
        RESULT_DIR / "rf_feature_importance.csv", index=False
    )

    print("\nTop 20 feature importances:")
    print(importance.head(20).to_string(index=False))

    # 11. Save final optimized model and parameters.
    joblib.dump(
        optimized_result["model"],
        RESULT_DIR / "rf_optimized_model.joblib",
        compress=3
    )

    with open(
        RESULT_DIR / "rf_best_parameters.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(fine_params, f, indent=4, default=str)

    cv_table = pd.DataFrame([
        {"Stage": "Baseline", **baseline_cv},
        {"Stage": "Random Search", **random_cv},
        {"Stage": "Fine-tuning", **fine_cv}
    ])
    cv_table.to_csv(
        RESULT_DIR / "rf_cross_validation_comparison.csv",
        index=False
    )

    # 12. Finish.
    elapsed = (time.time() - total_start) / 60

    print("\n" + "=" * 70)
    print("RANDOM FOREST TRAINING AND OPTIMIZATION COMPLETED")
    print("=" * 70)
    print(f"Full training rows used: {len(X_train):,}")
    print(f"Full testing rows used : {len(X_test):,}")
    print(f"Total time: {elapsed:.2f} minutes")
    print(f"Results saved in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
