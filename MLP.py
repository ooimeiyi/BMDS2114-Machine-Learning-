"""Train MLP for three-class traffic accident severity.

Run preprocessing.py first to create the Parquet files. Run this script from
the same project folder. Use --stage baseline or --stage tuned to run
one version, or run both to write a comparison.
"""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from threadpoolctl import threadpool_limits

from preprocessing import NOMINAL, TARGET_NAMES, load_split

from sklearn.neural_network import MLPClassifier

# Save figures when the script runs from a terminal without a display.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Match RandomForest.py so the models are compared on the same rows.
RESULT_DIR = Path(__file__).resolve().parent / "results" / "mlp"
RANDOM_STATE = 42
TUNE_ROWS = 100_000
FINAL_ROWS = 500_000  # Set to None to fit on all training rows.
IMPORTANCE_ROWS = 100_000
CV_FOLDS = 3
COARSE_TRIALS = 15
FINE_TRIALS = 12
LABELS = [0, 1, 2]
CLASS_NAMES = [TARGET_NAMES[label] for label in LABELS]

# Hidden layers learn nonlinear relationships between the encoded inputs.
# MLPClassifier uses softmax probabilities for the three severity classes.
BASELINE_PARAMS = {
    "hidden_layer_sizes": (64, 32),
    "alpha": 0.0001,
    "learning_rate_init": 0.001,
    "batch_size": 512,
}
COARSE_PARAMS = {
    "hidden_layer_sizes": [(32,), (64,), (64, 32), (96, 48), (128, 64)],
    "alpha": [0.00001, 0.0001, 0.001, 0.01],
    "learning_rate_init": [0.0003, 0.001, 0.003],
    "batch_size": [256, 512, 1024],
}


def make_model(params):
    """Build an MLP with Adam and a bounded training budget."""
    return MLPClassifier(
        activation="relu", solver="adam", max_iter=40,
        random_state=RANDOM_STATE, **params,
    )


def fine_space(best):
    """Search nearby widths, learning rates and regularization strengths."""
    layers = best["hidden_layer_sizes"]
    return {
        "hidden_layer_sizes": [
            tuple(max(8, round(width * factor)) for width in layers)
            for factor in (0.75, 1.0, 1.25)
        ],
        "alpha": [best["alpha"] * factor for factor in (0.5, 1.0, 2.0)],
        "learning_rate_init": [best["learning_rate_init"] * factor for factor in (0.5, 1.0, 2.0)],
        "batch_size": [best["batch_size"]],
    }


def stratified_rows(y, n):
    """Return sorted positions, keeping class proportions close to the source."""
    positions = np.arange(len(y))
    if n is None or n >= len(y):
        return positions
    sample, _ = train_test_split(
        positions, train_size=n, stratify=y, random_state=RANDOM_STATE
    )
    return np.sort(sample)


def run_search(X, y, cv, parameters, iterations, output_path):
    """Rank parameter sets using validation Macro F1 and save the search results."""
    combinations = int(np.prod([len(values) for values in parameters.values()]))
    search = RandomizedSearchCV(
        make_model({}),
        param_distributions=parameters,
        n_iter=min(iterations, combinations),
        scoring="f1_macro",
        cv=cv,
        refit=False,
        n_jobs=1,
        random_state=RANDOM_STATE,
        error_score="raise",
    )
    search.fit(X, y)
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
        output_path, index=False
    )
    return search.best_params_, float(search.best_score_)


def evaluate(model, X_test, y_test):
    """Measure all three classes on the complete held-out test split."""
    probabilities = model.predict_proba(X_test)
    predictions = model.classes_[probabilities.argmax(axis=1)]
    scores = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, average="macro", zero_division=0),
        "Recall": recall_score(y_test, predictions, average="macro", zero_division=0),
        "F1": f1_score(y_test, predictions, average="macro"),
        "F1 weighted": f1_score(y_test, predictions, average="weighted"),
        "ROC AUC": roc_auc_score(
            y_test, probabilities, labels=model.classes_, multi_class="ovr", average="macro"
        ),
    }
    report = classification_report(
        y_test, predictions, labels=LABELS, target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    per_class = pd.DataFrame(report).T.loc[CLASS_NAMES]
    return scores, per_class, predictions


def grouped_importance(model, X, y):
    """Measure the drop in Macro F1 after shuffling one original feature."""
    X = X.copy()
    groups = {}
    for col in X.columns:
        # Move related one-hot columns together so every row keeps a valid category.
        original = next((name for name in NOMINAL if col.startswith(name + "_")), col)
        if col in ("month_sin", "month_cos"):
            original = "month"
        groups.setdefault(original, []).append(col)

    rng = np.random.default_rng(RANDOM_STATE)
    baseline = f1_score(y, model.predict(X), average="macro")
    drops = {}
    for feature, columns in groups.items():
        values = X[columns].to_numpy(copy=True)
        repeated_drops = []
        for _ in range(3):
            X[columns] = values[rng.permutation(len(X))]
            score = f1_score(y, model.predict(X), average="macro")
            repeated_drops.append(baseline - score)
        X[columns] = values
        drops[feature] = np.mean(repeated_drops)
    return pd.Series(drops, name="Macro F1 drop").sort_values(ascending=False)


def save_plots(y_test, predictions, importance, output_dir):
    """Save the confusion matrix and importance plot for one version."""
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=LABELS, display_labels=CLASS_NAMES,
        cmap="Blues", values_format=",d", ax=axis,
    )
    figure.tight_layout()
    figure.savefig(output_dir / "confusion.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    importance.sort_values().plot.barh(ax=axis)
    axis.set_xlabel("Drop in Macro F1 after shuffling")
    figure.tight_layout()
    figure.savefig(output_dir / "perm_importance.png", dpi=150)
    plt.close(figure)


def save_version(stage, params, cv_score, X_final, y_final, X_test, y_test, report):
    """Fit a fresh estimator and write only to this version's result directory."""
    output_dir = RESULT_DIR / stage
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{stage}] Fitting and evaluating on the full test split", flush=True)
    start = perf_counter()
    model = make_model(params).fit(X_final, y_final)
    fit_seconds = perf_counter() - start
    scores, per_class, predictions = evaluate(model, X_test, y_test)
    check_rows = stratified_rows(y_final, TUNE_ROWS)
    train_f1 = f1_score(
        y_final[check_rows], model.predict(X_final.iloc[check_rows]), average="macro"
    )
    major_recall = float(per_class.loc[TARGET_NAMES[2], "recall"])
    metrics = pd.Series({
        **scores, "Major recall": major_recall, "CV F1": cv_score,
        "Train F1": train_f1, "Train-test F1 gap": train_f1 - scores["F1"],
        "Fit seconds": fit_seconds,
    }, name=stage)

    # Keep a model, metrics and plots for each version so either can be reviewed on its own.
    metrics.to_frame().T.to_csv(output_dir / "results_summary.csv", index_label="Version")
    per_class.to_csv(output_dir / "per_class.csv", index_label="Class")
    errors = pd.crosstab(
        pd.Series(y_test, name="Actual").map(TARGET_NAMES),
        pd.Series(predictions, name="Predicted").map(TARGET_NAMES),
    ).reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
    errors.to_csv(output_dir / "confusion.csv")
    pairs = [
        (int(errors.loc[actual, predicted]), actual, predicted)
        for actual in CLASS_NAMES for predicted in CLASS_NAMES if actual != predicted
    ]
    details = [
        *report, f"Version: {stage}", f"Parameters: {params}",
        "Precision, recall and F1 are macro averages unless a class is specified.",
        "\nMetrics", metrics.round(4).to_string(),
        "\nMisclassifications (actual -> predicted)",
    ]
    details.extend(
        f"{actual} -> {predicted}: {count:,}"
        for count, actual, predicted in sorted(pairs, reverse=True)
    )

    print(f"[{stage}] Measuring permutation importance and saving outputs", flush=True)
    positions = stratified_rows(y_test, IMPORTANCE_ROWS)
    importance = grouped_importance(model, X_test.iloc[positions], y_test[positions])
    importance.to_csv(output_dir / "feature_importance.csv")
    save_plots(y_test, predictions, importance, output_dir)
    joblib.dump(model, output_dir / "final_model.joblib", compress=3)
    (output_dir / "training_report.txt").write_text(
        "\n".join(details) + "\n", encoding="utf-8"
    )
    print(f"[{stage}] CV Macro F1: {cv_score:.4f} | Test Macro F1: {scores['F1']:.4f}")
    print(f"[{stage}] Results: {output_dir}")
    return metrics


def save_comparison(baseline, tuned):
    """Compare matching runs. A negative change records a drop in performance."""
    names = ["Accuracy", "Precision", "Recall", "F1", "F1 weighted",
             "ROC AUC", "Major recall", "CV F1"]
    comparison = pd.DataFrame({"Baseline": baseline[names], "Tuned": tuned[names]})
    comparison["Change (percentage points)"] = (
        comparison["Tuned"] - comparison["Baseline"]
    ) * 100
    comparison.to_csv(RESULT_DIR / "comparison.csv", index_label="Metric")

    figure, axis = plt.subplots(figsize=(8, 4))
    comparison.loc[
        ["Accuracy", "F1", "Major recall", "CV F1"], ["Baseline", "Tuned"]
    ].plot.bar(ax=axis, rot=0)
    axis.set_ylim(0, 1)
    axis.set_title("Before and after hyperparameter tuning")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "metrics_comparison.png", dpi=150)
    plt.close(figure)
    print("\nBefore and after tuning")
    print(comparison.round(4).to_string())
    print(f"Comparison: {RESULT_DIR / 'comparison.csv'}")


def main(stage="both"):
    """Run the baseline, the tuned version, or both on the same dataset split."""
    try:
        X_train, X_test, y_train, y_test = load_split()
    except FileNotFoundError as exc:
        raise SystemExit(f"Run preprocessing.py before training. Missing input: {exc.filename}") from exc

    y_train, y_test = y_train.to_numpy(), y_test.to_numpy()
    tune_rows = stratified_rows(y_train, TUNE_ROWS)
    final_rows = stratified_rows(y_train, FINAL_ROWS)
    X_tune, y_tune = X_train.iloc[tune_rows], y_train[tune_rows]
    X_final, y_final = X_train.iloc[final_rows], y_train[final_rows]
    del X_train, y_train

    # Reuse the same sampled rows, fold settings and held-out data for both versions.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    report = [
        "MLP — accident severity",
        f"CV rows: {len(y_tune):,} | Final training rows: {len(y_final):,} "
        f"| Test rows: {len(y_test):,} | Encoded inputs: {X_tune.shape[1]}",
    ]
    print("\n".join(report), flush=True)

    if stage in ("baseline", "both"):
        # Use fixed settings and skip the parameter searches.
        print("[baseline] Cross-validating fixed parameters", flush=True)
        baseline_score = cross_val_score(
            make_model(BASELINE_PARAMS), X_tune, y_tune,
            cv=cv, scoring="f1_macro", error_score="raise",
        ).mean()
        baseline_metrics = save_version(
            "baseline", BASELINE_PARAMS, baseline_score,
            X_final, y_final, X_test, y_test, report,
        )

    if stage in ("tuned", "both"):
        # Use CV Macro F1 to select parameters. The full test split is for evaluation.
        output_dir = RESULT_DIR / "tuned"
        output_dir.mkdir(parents=True, exist_ok=True)
        print("[tuned] Coarse randomized search", flush=True)
        coarse_params, coarse_score = run_search(
            X_tune, y_tune, cv, COARSE_PARAMS, COARSE_TRIALS, output_dir / "coarse_search.csv"
        )
        print("[tuned] Fine-tuning around the coarse winner", flush=True)
        fine_params, fine_score = run_search(
            X_tune, y_tune, cv, fine_space(coarse_params), FINE_TRIALS,
            output_dir / "fine_search.csv",
        )
        winner, params, score = max(
            [("Coarse search", coarse_params, coarse_score),
             ("Fine search", fine_params, fine_score)],
            key=lambda candidate: candidate[2],
        )
        tuning_report = [
            *report, f"Coarse CV Macro F1: {coarse_score:.6f}",
            f"Fine CV Macro F1: {fine_score:.6f}", f"Selected by CV Macro F1: {winner}",
        ]
        tuned_metrics = save_version(
            "tuned", params, score, X_final, y_final, X_test, y_test, tuning_report,
        )

    # Build the comparison only from scores produced together in this run.
    if stage == "both":
        save_comparison(baseline_metrics, tuned_metrics)


if __name__ == "__main__":
    parser = ArgumentParser(description="Train and compare the baseline and tuned versions.")
    parser.add_argument(
        "--stage", choices=("both", "baseline", "tuned"), default="both",
        help="Choose which version to run (default: both).",
    )
    args = parser.parse_args()
    # Limit BLAS threads to reduce oversubscription during repeated CV fits
    with threadpool_limits(limits=2, user_api="blas"):
        main(args.stage) 
