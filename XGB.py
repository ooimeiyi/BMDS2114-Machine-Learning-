from __future__ import annotations

import time
import warnings
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, auc)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from xgboost import DMatrix, XGBClassifier

from preprocessing import TARGET_NAMES, load_split

# Use a non-interactive backend so plots can be saved when running from a terminal.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Set shared paths and settings used throughout training and evaluation.
HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "xgboost_final"
RF_RESULT_DIR = HERE / "results" / "random_forest"
ENSEMBLE_RESULT_DIR = HERE / "results" / "rf_xgb_ensemble"
RANDOM_STATE = 42
TUNE_ROWS = 1_000_000  # stratified sample from the processed training split
CV_FOLDS = 3
N_ITER = 20
SHAP_ROWS = 5_000  # maximum test rows used for the SHAP summary
RF_TUNE_ROWS = 80_000
RF_FINAL_ROWS = 250_000
RF_N_ITER = 8
RF_WEIGHT = 0.5
LABELS = np.array([0, 1, 2])
NAMES = [TARGET_NAMES[int(i)] for i in LABELS]


# Keep CV evaluation unweighted; class weights affect fitting, not the score.
def macro_f1_scorer(estimator, X, y, sample_weight=None):
    return f1_score(y, estimator.predict(X), average="macro", zero_division=0)


SCORING = macro_f1_scorer
BASELINE_PARAMS = {"n_estimators": 150, "max_depth": 4, "learning_rate": 0.05,
                   "min_child_weight": 3, "subsample": 0.8,
                   "colsample_bytree": 0.8, "reg_lambda": 2.0}

PARAM_DISTRIBUTIONS = {
    # Keep the search modest to reduce overfitting to the CV folds.
    "n_estimators": [150, 200, 250, 300, 350],  # Number of boosting trees
    "max_depth": [3, 4, 5, 6],                  # Maximum depth of each tree
    "learning_rate": [0.03, 0.05, 0.08, 0.1],   # Controls how much each tree contributes
    "min_child_weight": [3, 5, 10, 15],         # Minimum weight required in a child node 
    "subsample": [0.7, 0.8, 0.9],               # Percentage of training samples used per tree
    "colsample_bytree": [0.65, 0.8, 0.95],      # Percentage of features used per tree 
    "gamma": [0, 0.1, 0.3, 0.7],                # Minimum loss reduction required to split a node
    "reg_alpha": [0, 0.01, 0.1],                # L1 regularisation to reduce overfitting
    "reg_lambda": [1.0, 2.0, 5.0, 10.0],        # L2 regularisation to control model complexity
}
RF_BASELINE_PARAMS = {
    "n_estimators": 120,        # Number of trees in the Random Forest
    "max_depth": 16,            # Maximum depth of each tree
    "min_samples_leaf": 2,      # Minimum samples required in each leaf node
    "max_features": "sqrt",     # Number of features considered for each split
}
RF_PARAM_DISTRIBUTIONS = {
    "n_estimators": [100, 150, 200],    # Number of trees to test
    "max_depth": [12, 16, 22, None],    # Maximum tree depth to test (None means unlimited)
    "min_samples_split": [2, 5, 10],    # Minimum samples required to split a node
    "min_samples_leaf": [1, 2, 4],      # Minimum samples required in a leaf node
    "max_features": ["sqrt", 0.7],      # Number or percentage of features considered per split
}


# Create a multiclass XGBoost classifier with consistent training settings.
def xgb_classifier(params):
    return XGBClassifier(objective="multi:softprob", num_class=3,
                         eval_metric="mlogloss", tree_method="hist",
                         random_state=RANDOM_STATE, n_jobs=-1, verbosity=0, **params)


# Create a Random Forest model for the RF + XGBoost probability ensemble.
def random_forest_classifier(params):
    return RandomForestClassifier(
        bootstrap=True, random_state=RANDOM_STATE, n_jobs=-1, **params
    )


# Average probabilities from the fine-tuned XGBoost and Random Forest models.
def ensemble_probabilities(xgb_model, rf_model, X, rf_weight=RF_WEIGHT):
    xgb_prob = xgb_model.predict_proba(X)
    rf_prob = rf_model.predict_proba(X)
    rf_aligned = np.zeros_like(xgb_prob)
    for source_idx, class_label in enumerate(rf_model.classes_):
        target_idx = int(np.where(xgb_model.classes_ == class_label)[0][0])
        rf_aligned[:, target_idx] = rf_prob[:, source_idx]
    return (1.0 - rf_weight) * xgb_prob + rf_weight * rf_aligned


# Select a reproducible, class-balanced subset of row indices for tuning.
def stratified_rows(y, n):
    if n >= len(y):
        return np.arange(len(y))
    selected, _ = train_test_split(np.arange(len(y)), train_size=n,
                                   stratify=y, random_state=RANDOM_STATE)
    return np.sort(selected)


# Calculate overall and per-class classification metrics from predictions.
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


def build_class_metrics_with_accuracy(class_tables, model_summary):
    """Combine class metrics with one-vs-rest, macro-average, and overall accuracy."""
    rows = []
    for model_name, per_class in class_tables.items():
        total_records = int(per_class["Rows"].sum())
        class_accuracies = {}

        for class_name, values in per_class.iterrows():
            true_positive = int(round(values["Recall"] * values["Rows"]))
            false_negative = int(values["Rows"] - true_positive)
            false_positive = int(round(
                true_positive / values["Precision"] - true_positive
            )) if values["Precision"] else 0
            class_accuracy = 1.0 - (false_positive + false_negative) / total_records
            class_accuracies[class_name] = class_accuracy
            rows.append({
                "Model": model_name,
                "Class / Average": class_name,
                "Accuracy": class_accuracy,
                "Precision": values["Precision"],
                "Recall": values["Recall"],
                "F1-score": values["F1"],
                "Records": int(values["Rows"]),
            })

        rows.append({
            "Model": model_name,
            "Class / Average": "Macro Average",
            "Accuracy": float(np.mean(list(class_accuracies.values()))),
            "Precision": float(per_class["Precision"].mean()),
            "Recall": float(per_class["Recall"].mean()),
            "F1-score": float(per_class["F1"].mean()),
            "Records": total_records,
        })
        rows.append({
            "Model": model_name,
            "Class / Average": "Overall test metrics",
            "Accuracy": float(model_summary.loc[model_name, "Accuracy"]),
            "Precision": float(model_summary.loc[model_name, "Precision"]),
            "Recall": float(model_summary.loc[model_name, "Recall"]),
            "F1-score": float(model_summary.loc[model_name, "F1"]),
            "Records": total_records,
        })

    return pd.DataFrame(rows)


# Compare unweighted and balanced fitting on a held-out validation partition.
def select_class_weight(model_factory, params, X_fit, y_fit, X_val, y_val):
    candidates = []
    for class_weight in (None, "balanced"):
        model = model_factory(params)
        fit_kwargs = {}
        if class_weight == "balanced":
            fit_kwargs["sample_weight"] = compute_sample_weight(
                class_weight="balanced", y=y_fit
            )
        model.fit(X_fit, y_fit, **fit_kwargs)
        predictions = model.predict(X_val)
        mean4 = float(np.mean([
            accuracy_score(y_val, predictions),
            precision_score(y_val, predictions, average="macro", zero_division=0),
            recall_score(y_val, predictions, average="macro", zero_division=0),
            f1_score(y_val, predictions, average="macro", zero_division=0),
        ]))
        candidates.append({
            "class_weight": class_weight,
            "validation_mean4": mean4,
        })
    # Stable ordering means ties retain None, matching the LR candidate behavior.
    return max(candidates, key=lambda item: item["validation_mean4"]), candidates


# Return balanced per-row weights for models that accept sample_weight.
def balanced_sample_weights(y):
    return compute_sample_weight(class_weight="balanced", y=np.asarray(y))


# Fit a model with the selected weighting mode, using per-row weights when balanced.
def fit_with_class_weight(model, X, y, class_weight):
    if class_weight == "balanced":
        return model.fit(X, y, sample_weight=balanced_sample_weights(y))
    return model.fit(X, y)


# Save XGBoost gain scores and class-specific SHAP contribution summaries.
def explain_features(model, X_test, y_test):
    # Built-in importance estimates each feature's normalized contribution to tree splits.
    gain = pd.DataFrame({
        "Feature": X_test.columns,
        "Gain importance": model.feature_importances_,
    }).sort_values("Gain importance", ascending=False)

    # Use a fixed stratified test sample to keep the SHAP calculation manageable.
    sample_idx = stratified_rows(y_test, min(SHAP_ROWS, len(y_test)))
    X_sample = X_test.iloc[sample_idx]
    dmatrix = DMatrix(X_sample, feature_names=list(X_sample.columns))
    contributions = np.asarray(
        model.get_booster().predict(dmatrix, pred_contribs=True)
    )
    n_features = X_test.shape[1]

    # Support XGBoost output shaped as either a flattened array or a class-wise array.
    if contributions.ndim == 2:
        if contributions.shape[1] == len(LABELS) * (n_features + 1):
            contributions = contributions.reshape(
                len(X_sample), len(LABELS), n_features + 1
            )
        elif contributions.shape[1] == n_features + 1:
            contributions = contributions[:, np.newaxis, :]
    elif contributions.ndim == 3 and contributions.shape[1] == n_features + 1:
        contributions = contributions.transpose(0, 2, 1)
    if contributions.ndim != 3 or contributions.shape[2] != n_features + 1:
        raise ValueError(f"Unexpected XGBoost SHAP contribution shape: {contributions.shape}")

    # The last value is the base prediction; average absolute feature contributions.
    class_importance = np.abs(contributions[:, :, :-1]).mean(axis=0)
    shap = pd.DataFrame({
        "Feature": X_test.columns,
        **{f"Mean abs SHAP ({NAMES[i]})": class_importance[i]
           for i in range(min(len(NAMES), class_importance.shape[0]))},
    })
    class_columns = [c for c in shap.columns if c.startswith("Mean abs SHAP (")]
    shap["Mean abs SHAP (overall)"] = shap[class_columns].mean(axis=1)
    shap = shap.sort_values("Mean abs SHAP (overall)", ascending=False)
    return gain, shap, len(X_sample)


# Plot the strongest built-in gain scores and overall SHAP values.
def save_importance_plots(gain, shap):
    figure, axes = plt.subplots(1, 2, figsize=(14, 7))
    gain_top = gain.head(20).sort_values("Gain importance")
    gain_top.plot.barh(x="Feature", y="Gain importance", ax=axes[0], legend=False)
    axes[0].set_title("XGBoost feature importance (gain)")
    axes[0].set_xlabel("Gain importance")

    shap_top = shap.head(20).sort_values("Mean abs SHAP (overall)")
    shap_top.plot.barh(x="Feature", y="Mean abs SHAP (overall)", ax=axes[1], legend=False)
    axes[1].set_title("Mean absolute SHAP value")
    axes[1].set_xlabel("Mean absolute SHAP")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "xgb_feature_importance.png", dpi=160)
    plt.close(figure)


# Draw the confusion matrix for the chosen final predictions.
def save_confusion_plots(y_test, predictions):
    """Save the final ensemble confusion matrix as a single chart."""
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=LABELS, display_labels=NAMES,
        values_format=",d", cmap="Blues", ax=axis, colorbar=True,
    )
    axis.set_title("XGBoost - Confusion Matrix")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "xgb_confusion_rf_xgb_ensemble.png", dpi=200)
    plt.close(figure)

def save_roc_plot(y_test, probabilities):
    """Save one-vs-rest ROC curves for the final RF + XGBoost ensemble."""
    y_binary = label_binarize(y_test, classes=LABELS)
    figure, axis = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(y_binary[:, i], probabilities[:, i])
        axis.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    axis.plot([0, 1], [0, 1], "k--", label="Random Guess")
    axis.set(
        xlim=(0, 1), ylim=(0, 1.02),
        xlabel="False Positive Rate", ylabel="True Positive Rate",
        title="XGBoost - Multi-class ROC Curve",
    )
    axis.grid(alpha=0.3)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "roc_curve.png", dpi=200)
    plt.close(figure)


# Count incorrect predictions and plot descriptive feature-profile differences.
def save_error_analysis(X_test, y_test, predictions):
    y_test = np.asarray(y_test, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    incorrect = predictions != y_test

    # Compare encoded feature averages for incorrect and correct predictions.
    values = X_test.to_numpy(dtype=np.float64)
    incorrect_mean = values[incorrect].mean(axis=0) if incorrect.any() else np.zeros(values.shape[1])
    correct_mean = values[~incorrect].mean(axis=0) if (~incorrect).any() else np.zeros(values.shape[1])
    profile = pd.DataFrame({
        "Feature": X_test.columns,
        "Mean when incorrect": incorrect_mean,
        "Mean when correct": correct_mean,
    })
    profile["Absolute mean difference"] = (
        profile["Mean when incorrect"] - profile["Mean when correct"]
    ).abs()
    profile = profile.sort_values("Absolute mean difference", ascending=False)
    # Plot the features with the largest average-value differences between error groups.
    top_profile = profile.head(20).sort_values("Absolute mean difference")
    figure, axis = plt.subplots(figsize=(9, 7))
    top_profile.plot.barh(
        x="Feature", y="Absolute mean difference", ax=axis, legend=False
    )
    axis.set_title("Feature mean differences: incorrect vs correct predictions")
    axis.set_xlabel("Absolute difference in encoded feature mean")
    figure.tight_layout()
    figure.savefig(RESULT_DIR / "xgb_error_feature_profile.png", dpi=160)
    plt.close(figure)
    return int(incorrect.sum())


# Run tuning, train final models, evaluate them, and save metrics and artifacts.
def main():
    # Prepare output folder, timer, and the preprocessed train/test split.
    warnings.filterwarnings("ignore", category=UserWarning)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    RF_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ENSEMBLE_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    X_train, X_test, y_train, y_test = load_split()
    y_train, y_test = y_train.to_numpy(dtype=int), y_test.to_numpy(dtype=int)

    # Tune XGBoost on a stratified subset; reserve the held-out test split for final evaluation.
    tune_idx = stratified_rows(y_train, min(TUNE_ROWS, len(y_train)))
    X_tune, y_tune = X_train.iloc[tune_idx].reset_index(drop=True), y_train[tune_idx]
    print(f"Training rows: {len(y_train):,}; fine-tuning rows: {len(y_tune):,}; "
          f"test rows: {len(y_test):,}")

    # Train and tune both XGBoost variants with balanced sample weights.
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    xgb_tune_weights = balanced_sample_weights(y_tune)
    baseline_cv = float(cross_val_score(
        xgb_classifier(BASELINE_PARAMS), X_tune, y_tune, cv=cv, scoring=SCORING,
        n_jobs=1, params={"sample_weight": xgb_tune_weights}).mean())
    search = RandomizedSearchCV(
        xgb_classifier({}), PARAM_DISTRIBUTIONS, n_iter=N_ITER, cv=cv,
        scoring=SCORING, refit=False, random_state=RANDOM_STATE,
        n_jobs=1, verbose=1,
    ).fit(X_tune, y_tune, sample_weight=xgb_tune_weights)
    best_params = dict(search.best_params_)
    fine_cv = float(search.best_score_)

    # Re-score the selected parameters with the same weighted CV used for the baseline.
    check_cv = float(cross_val_score(
        xgb_classifier(best_params), X_tune, y_tune, cv=cv, scoring=SCORING,
        n_jobs=1, params={"sample_weight": xgb_tune_weights}).mean())
    print(f"Search CV F1: {fine_cv:.4f} | best_params re-scored with baseline method: {check_cv:.4f}")
    print("XGBoost baseline and fine-tuned models use balanced sample weights.")

    # Tune Random Forest and reserve a validation partition for its weighting choice.
    rf_tune_idx = stratified_rows(y_train, min(RF_TUNE_ROWS, len(y_train)))
    X_rf_tune, y_rf_tune = X_train.iloc[rf_tune_idx], y_train[rf_tune_idx]
    rf_fit_idx, rf_val_idx = train_test_split(
        np.arange(len(y_rf_tune)), test_size=0.2, stratify=y_rf_tune,
        random_state=RANDOM_STATE,
    )
    X_rf_fit, y_rf_fit = X_rf_tune.iloc[rf_fit_idx], y_rf_tune[rf_fit_idx]
    X_rf_val, y_rf_val = X_rf_tune.iloc[rf_val_idx], y_rf_tune[rf_val_idx]
    rf_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rf_search = RandomizedSearchCV(
        random_forest_classifier({}), RF_PARAM_DISTRIBUTIONS, n_iter=RF_N_ITER,
        cv=rf_cv, scoring=SCORING, refit=False, random_state=RANDOM_STATE,
        n_jobs=1, verbose=1,
    ).fit(X_rf_fit, y_rf_fit)
    rf_best_params = dict(rf_search.best_params_)
    rf_weight, rf_weight_scores = select_class_weight(
        random_forest_classifier, rf_best_params, X_rf_fit, y_rf_fit,
        X_rf_val, y_rf_val,
    )
    rf_cv_fit_params = {}
    if rf_weight["class_weight"] == "balanced":
        rf_cv_fit_params["params"] = {
            "sample_weight": balanced_sample_weights(y_rf_fit)
        }
    rf_selected_cv = float(cross_val_score(
        random_forest_classifier(rf_best_params), X_rf_fit, y_rf_fit,
        cv=rf_cv, scoring=SCORING, n_jobs=1, **rf_cv_fit_params,
    ).mean())
    print(f"Random Forest class weight: {rf_weight['class_weight']}; "
          f"validation mean4 scores: {rf_weight_scores}; "
          f"selected-weight CV F1: {rf_selected_cv:.4f}")
    # Fit final XGBoost models with balanced weights on all training rows.
    xgb_train_weights = balanced_sample_weights(y_train)
    baseline = xgb_classifier(BASELINE_PARAMS).fit(
        X_train, y_train, sample_weight=xgb_train_weights
    )
    fine_tuned = xgb_classifier(best_params).fit(
        X_train, y_train, sample_weight=xgb_train_weights
    )
    # Fit the tuned Random Forest with its selected weighting and combine it with XGBoost.
    rf_final_idx = stratified_rows(y_train, min(RF_FINAL_ROWS, len(y_train)))
    X_rf_final, y_rf_final = X_train.iloc[rf_final_idx], y_train[rf_final_idx]
    rf_model = fit_with_class_weight(
        random_forest_classifier(rf_best_params), X_rf_final, y_rf_final,
        rf_weight["class_weight"],
    )
    ensemble_bundle = {
        "xgb_model": fine_tuned,
        "random_forest_model": rf_model,
        "random_forest_weight": RF_WEIGHT,
        "class_weighting": {
            "baseline_xgboost": "balanced",
            "fine_tuned_xgboost": "balanced",
            "random_forest": rf_weight["class_weight"],
            "selection_metric": "mean4: accuracy, macro precision, macro recall, macro F1",
        },
    }
    joblib.dump(ensemble_bundle, RESULT_DIR / "xgb_rf_ensemble.joblib", compress=3)
    joblib.dump(rf_model, RF_RESULT_DIR / "rf_fine_tuned.joblib", compress=3)
    joblib.dump(
        ensemble_bundle, ENSEMBLE_RESULT_DIR / "rf_xgb_ensemble.joblib", compress=3
    )

    # Save standalone Random Forest importance scores from the fitted RF model.
    rf_importance = pd.DataFrame({
        "Feature": X_train.columns,
        "Importance": rf_model.feature_importances_,
    }).sort_values("Importance", ascending=False)
    rf_importance.to_csv(RF_RESULT_DIR / "rf_feature_importance.csv", index=False)

    # Explain the fine-tuned model and save the importance charts.
    gain_importance, shap_importance, shap_rows = explain_features(
        fine_tuned, X_test, y_test
    )
    save_importance_plots(gain_importance, shap_importance)

    # Compare XGBoost baseline, XGBoost fine-tuned, and their RF soft-voting ensemble.
    rows, class_tables, predictions = [], {}, {}
    base_probs = baseline.predict_proba(X_test)
    fine_probs = fine_tuned.predict_proba(X_test)
    ensemble_probs = ensemble_probabilities(fine_tuned, rf_model, X_test)
    for name, probs, pred, cv_score in [
        ("XGBoost baseline", base_probs, None, baseline_cv),
        ("XGBoost fine-tuned", fine_probs, None, fine_cv),
        ("RF + XGBoost ensemble", ensemble_probs, None, np.nan),
    ]:
        metrics, pred, per_class = score(y_test, probs, pred)
        rows.append({"Model": name, **metrics, "CV F1": cv_score})
        class_tables[name] = per_class
        predictions[name] = pred
    summary = pd.DataFrame(rows)

    # Evaluate and save the standalone tuned Random Forest outputs.
    rf_probs = rf_model.predict_proba(X_test)
    rf_metrics, rf_predictions, rf_per_class = score(y_test, rf_probs)
    rf_summary = pd.DataFrame([{
        "Model": "Random Forest fine-tuned",
        **rf_metrics,
        "CV F1": rf_selected_cv,
    }])
    rf_summary.to_csv(RF_RESULT_DIR / "rf_results_summary.csv", index=False)
    rf_per_class.to_csv(RF_RESULT_DIR / "rf_per_class.csv", index_label="Class")
    all_class_tables = {**class_tables, "Random Forest fine-tuned": rf_per_class}
    all_model_summary = pd.concat([summary, rf_summary], ignore_index=True).set_index("Model")
    class_metrics_with_accuracy = build_class_metrics_with_accuracy(
        all_class_tables, all_model_summary
    )
    class_metrics_with_accuracy.to_csv(
        RESULT_DIR / "xgb_class_metrics_with_accuracy.csv", index=False
    )
    class_metrics_with_accuracy.to_csv(
        ENSEMBLE_RESULT_DIR / "class_metrics_with_accuracy.csv", index=False
    )
    pd.DataFrame(
        confusion_matrix(y_test, rf_predictions, labels=LABELS),
        index=NAMES, columns=NAMES,
    ).to_csv(RF_RESULT_DIR / "rf_confusion_fine_tuned.csv")
    (RF_RESULT_DIR / "rf_best_params.json").write_text(json.dumps({
        "random_forest_best_parameters": rf_best_params,
        "selected_class_weight": rf_weight,
        "class_weight_candidates": rf_weight_scores,
        "validation_metric": "mean4: accuracy, macro precision, macro recall, macro F1",
        "selected_weight_cv_f1": rf_selected_cv,
        "parameter_search_cv_f1_unweighted": float(rf_search.best_score_),
        "tuning_rows": len(y_rf_tune),
        "final_fit_rows": len(y_rf_final),
    }, indent=2), encoding="utf-8")
    (RF_RESULT_DIR / "rf_report.txt").write_text(
        "Random Forest fine-tuned evaluation\n"
        f"Selected parameters: {rf_best_params!r}\n"
        f"Selected class weight: {rf_weight['class_weight']}\n"
        f"Weight validation candidates: {rf_weight_scores!r}\n"
        f"Tuning rows: {len(y_rf_tune):,}; final fit rows: {len(y_rf_final):,}\n"
        "CV F1 is unweighted macro F1; sample weights affect model fitting only.\n\n"
        + rf_summary.round(4).to_string(index=False) + "\n",
        encoding="utf-8",
    )

    # Save the RF + XGBoost ensemble-specific comparison and evaluation outputs.
    ensemble_name = "RF + XGBoost ensemble"
    ensemble_summary = summary[summary["Model"] == ensemble_name].copy()
    comparison_names = [
        "XGBoost baseline", "XGBoost fine-tuned", "Random Forest fine-tuned",
        ensemble_name,
    ]
    rf_xgb_comparison = pd.concat([
        summary[summary["Model"].isin(comparison_names[:-1])],
        rf_summary,
        ensemble_summary,
    ], ignore_index=True)
    rf_xgb_comparison.to_csv(
        ENSEMBLE_RESULT_DIR / "rf_xgb_test_comparison.csv", index=False
    )
    ensemble_summary.to_csv(
        ENSEMBLE_RESULT_DIR / "ensemble_results_summary.csv", index=False
    )
    class_tables[ensemble_name].to_csv(
        ENSEMBLE_RESULT_DIR / "ensemble_per_class.csv", index_label="Class"
    )
    pd.DataFrame(
        confusion_matrix(y_test, predictions[ensemble_name], labels=LABELS),
        index=NAMES, columns=NAMES,
    ).to_csv(ENSEMBLE_RESULT_DIR / "ensemble_confusion.csv")
    (ENSEMBLE_RESULT_DIR / "ensemble_report.txt").write_text(
        "RF + XGBoost 50/50 soft-voting ensemble evaluation\n"
        f"XGBoost component class weight: balanced\n"
        f"Random Forest component class weight: {rf_weight['class_weight']}\n"
        f"Random Forest validation mean4 candidates: {rf_weight_scores!r}\n"
        f"RF probability share: {RF_WEIGHT:.0%}; XGBoost probability share: {1-RF_WEIGHT:.0%}\n\n"
        + ensemble_summary.round(4).to_string(index=False) + "\n",
        encoding="utf-8",
    )

    # Inspect ensemble mistakes and draw its confusion matrices.
    error_count = save_error_analysis(
        X_test, y_test, predictions["RF + XGBoost ensemble"]
    )
    save_confusion_plots(y_test, predictions["RF + XGBoost ensemble"])
    save_roc_plot(y_test, ensemble_probs)

    # Save model scores, class metrics, search settings, and confusion matrices.
    summary.to_csv(RESULT_DIR / "xgb_results_summary.csv", index=False)
    (RESULT_DIR / "xgb_best_params.json").write_text(json.dumps({
        "xgb_best_parameters": best_params,
        "xgb_search_cv_f1": fine_cv,
        "xgb_rescored_cv_f1": check_cv,
        "cv_f1_scoring": "unweighted macro F1; sample weights apply only during model fitting",
        "xgboost_class_weighting": "balanced",
        "random_forest_best_parameters": rf_best_params,
        "random_forest_cv_f1": float(rf_search.best_score_),
        "random_forest_selected_weight_cv_f1": rf_selected_cv,
        "random_forest_weight": RF_WEIGHT,
        "random_forest_class_weight_selection": {
            "selected": rf_weight,
            "candidates": rf_weight_scores,
            "validation_rows": len(y_rf_val),
        },
        "random_forest_tuning_rows": len(y_rf_tune),
        "random_forest_final_fit_rows": len(y_rf_final),
    }, indent=2), encoding="utf-8")
    pd.concat(class_tables, names=["Stage", "Class"]).to_csv(RESULT_DIR / "xgb_per_class.csv")
    summary_display = summary.rename(columns={
        "Model": "模型", "F1": "Macro F1", "F1 weighted": "Weighted F1",
    })
    summary_display["CV F1"] = summary_display["CV F1"].map(
        lambda value: "—" if pd.isna(value) else f"{value:.4f}"
    )
    # Write a readable report and print key results to the console.
    (RESULT_DIR / "xgb_final_report.txt").write_text(
        "XGBoost baseline, fine-tuned XGBoost, and RF + XGBoost ensemble\n"
        f"Fine-tuning used {len(y_tune):,} stratified rows from the training split.\n"
        f"Selected XGBoost parameters: {best_params!r}\n"
        f"Selected Random Forest parameters: {rf_best_params!r}\n"
        f"Random Forest fit used {len(y_rf_final):,} stratified training rows.\n"
        "Class weights: XGBoost baseline=balanced, XGBoost fine-tuned=balanced; "
        f"Random Forest={rf_weight['class_weight']} (chosen on validation mean4).\n"
        "CV F1 reports unweighted macro F1; balanced sample weights are used only when fitting.\n"
        f"Ensemble probabilities use {RF_WEIGHT:.0%} Random Forest and {1 - RF_WEIGHT:.0%} XGBoost.\n"
        f"XGBoost feature-importance and SHAP plots use {shap_rows:,} stratified test rows.\n"
        f"Ensemble incorrect predictions: {error_count:,}; feature profile is saved as a plot.\n\n"
        + summary_display.round(4).to_string(index=False)
        + f"\n\nTotal run time: {(time.time() - started) / 60:.1f} min\n",
        encoding="utf-8")
    print("\nXGBoost and RF ensemble results:")
    console_summary = summary_display.rename(columns={"模型": "Model"})
    console_summary["CV F1"] = console_summary["CV F1"].replace("—", "-")
    print(console_summary.round(4).to_string(index=False))
    print("\nSelected Parameters:")
    print(json.dumps({"XGBoost": best_params, "Random Forest": rf_best_params}, indent=2, sort_keys=True))
    print("\nRF + XGBOOST ENSEMBLE TEST CLASSIFICATION REPORT")
    print(classification_report(
        y_test, predictions["RF + XGBoost ensemble"], labels=LABELS,
        target_names=NAMES, zero_division=0
    ))
    print(f"Saved XGBoost and ensemble models and results to {RESULT_DIR}")


# Start the workflow when this script is run directly.
if __name__ == "__main__":
    main()
