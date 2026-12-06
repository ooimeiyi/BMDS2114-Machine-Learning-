"""Logistic Regression: GridSearchCV tuning, threshold search and final evaluation."""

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
    roc_curve, auc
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
THRESHOLD_GRID = np.round(np.arange(0.20, 0.61, 0.025), 3)
OBJECTIVE = "mean4"
MIN_GAIN = 0.0005
CV_FOLDS = 3
OUT = Path("results/logistic_regression")

CLASSES = np.array([0, 1, 2])
PARAM_GRID = {
    "C": [0.1, 1.0, 3.0],
    "class_weight": [None, "balanced"],
}


# MODEL
def create_model(C=1.0, class_weight=None):
    return LogisticRegression(
        solver="saga", l1_ratio=0, C=C,
        class_weight=class_weight, max_iter=MAX_ITER,
        tol=TOL, random_state=42
    )


def decide(prob, t_minor=None, t_major=None):
    if t_minor is None or t_major is None:
        return prob.argmax(axis=1).astype(np.int8)
    major = prob[:, 2] >= t_major
    minor = (~major) & (prob[:, 1] >= t_minor)
    return np.where(major, 2, np.where(minor, 1, 0)).astype(np.int8)


def probabilities(model, X):
    out = np.empty((len(X), 3), dtype=np.float32)
    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        batch = X.iloc[start:end] if hasattr(X, "iloc") else X[start:end]
        out[start:end] = model.predict_proba(batch)
    return out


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


def objective(m):
    if OBJECTIVE == "macro_f1":
        return m["Macro F1"]
    return np.mean([m["Accuracy"], m["Precision"], m["Recall"], m["Macro F1"]])


def fast_objective(y, pred):
    cm = np.bincount(3 * y.astype(int) + pred.astype(int), minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    pred_n, true_n = cm.sum(axis=0), cm.sum(axis=1)
    p = np.divide(tp, pred_n, out=np.zeros(3), where=pred_n > 0)
    r = np.divide(tp, true_n, out=np.zeros(3), where=true_n > 0)
    f = np.divide(2*p*r, p+r, out=np.zeros(3), where=p+r > 0)
    m = {"Accuracy": tp.sum()/cm.sum(), "Precision": p.mean(),
         "Recall": r.mean(), "Macro F1": f.mean()}
    return objective(m)


def search_thresholds(prob, y):
    base = fast_objective(y, decide(prob))
    best_score, best_pair = base, (None, None)

    for major in THRESHOLD_GRID:
        for minor in THRESHOLD_GRID:
            score = fast_objective(y, decide(prob, minor, major))
            if score > best_score:
                best_score, best_pair = score, (float(minor), float(major))

    if best_score < base + MIN_GAIN:
        return None, None, base, base
    return *best_pair, best_score, base


# DATA
def load_data():
    print("\n[1/6] Loading data...")
    X_train, X_test, y_train, y_test = load_split()
    y_train, y_test = np.asarray(y_train).ravel(), np.asarray(y_test).ravel()
    print(f"Train: {len(y_train):,} | Test: {len(y_test):,} | Features: {X_train.shape[1]}")
    return X_train, X_test, y_train, y_test


def make_validation_sample(X_train, y_train):
    print("\n[2/6] Preparing validation data...")
    idx, _ = train_test_split(
        np.arange(len(y_train)), train_size=min(SAMPLE_SIZE, len(y_train)),
        stratify=y_train, random_state=42
    )
    X_sample = X_train.iloc[idx] if hasattr(X_train, "iloc") else X_train[idx]
    y_sample = y_train[idx]
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_sample, y_sample, test_size=0.2, stratify=y_sample, random_state=42
    )
    return X_sample, y_sample, X_fit, X_val, y_fit, y_val


# GRID SEARCH
def scorer(model, X, y):
    pred = model.predict(X)
    return objective({
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
    })


def grid_search(X, y, param_grid):
    search = GridSearchCV(
        create_model(), param_grid, scoring=scorer,
        cv=StratifiedKFold(CV_FOLDS, shuffle=True, random_state=42),
        n_jobs=1, refit=False
    )
    search.fit(X, y)
    print(pd.DataFrame(search.cv_results_)[
        ["param_C", "param_class_weight", "mean_test_score", "std_test_score"]
    ].round(4).to_string(index=False))
    return search.best_params_


# TRAINING AND TUNING
def run_baseline(X_fit, y_fit, X_val, y_val, scored_on):
    print("\n[3/6] Baseline...")
    model = create_model().fit(X_fit, y_fit)
    prob = model.predict_proba(X_val)
    m = metrics(y_val, decide(prob), prob)
    print("Baseline Macro F1:", round(m["Macro F1"], 4))
    return model, [{"Stage": "Baseline", "Scored on": scored_on, **m}]


def tune_candidates(X_fit, y_fit, X_val, y_val, scored_on):
    print("\n[4/6] GridSearchCV tuning...")
    best_params = grid_search(X_fit, y_fit, PARAM_GRID)
    print("Best parameters:", best_params)
    prob = create_model(**best_params).fit(X_fit, y_fit).predict_proba(X_val)
    return best_params, [{"Stage": "Tuned (GridSearchCV)", "Scored on": scored_on,
                          **metrics(y_val, decide(prob), prob)}]


def fine_tune(best_params, X_fit, y_fit, X_val, y_val, scored_on):
    print("\n[5/6] Fine-tuning (GridSearchCV)...")
    C = best_params["C"]
    fine_grid = {"C": sorted({C / 2, C, C * 2}), "class_weight": [best_params["class_weight"]]}
    fine_params = grid_search(X_fit, y_fit, fine_grid)
    print("Best parameters:", fine_params)
    prob = create_model(**fine_params).fit(X_fit, y_fit).predict_proba(X_val)
    return fine_params, [{"Stage": "Fine-tuned (GridSearchCV)", "Scored on": scored_on,
                          **metrics(y_val, decide(prob), prob)}]


# THRESHOLD SEARCH
def find_thresholds(fine_params, X_sample, y_sample):
    print("\nSearching thresholds using 5-fold OOF probabilities...")
    prob = cross_val_predict(
        create_model(**fine_params), X_sample, y_sample,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method="predict_proba"
    )
    t_minor, t_major, score, base = search_thresholds(prob, y_sample)

    if t_minor is None:
        print(f"No threshold pair beat argmax by {MIN_GAIN}; using argmax.")
    else:
        print(f"Minor >= {t_minor:.3f}, Major >= {t_major:.3f}")
        print(f"Argmax: {base:.4f} -> Thresholds: {score:.4f}")
        print(pd.DataFrame({
            "argmax": metrics(y_sample, decide(prob), prob),
            "thresholds": metrics(y_sample, decide(prob, t_minor, t_major), prob)
        }).T.to_string(float_format=lambda x: f"{x:.4f}"))

    return t_minor, t_major


# TEST COMPARISON
def compare_on_test(baseline, fine_params, X_fit, y_fit, X_test, y_test,
                    t_minor, t_major, scored_on):
    print("\nScoring 80k-row models on the full test set...")
    tuned = create_model(**fine_params).fit(X_fit, y_fit)
    rows = []

    for name, model in [("Baseline (80k rows)", baseline), ("Tuned (80k rows)", tuned)]:
        prob = probabilities(model, X_test)
        rows.append({"Stage": name, "Scored on": scored_on,
                     **metrics(y_test, decide(prob), prob)})

        if name.startswith("Tuned") and t_minor is not None:
            rows.append({"Stage": "Tuned + thresholds (80k rows)",
                         "Scored on": scored_on,
                         **metrics(y_test, decide(prob, t_minor, t_major), prob)})
        del prob

    del tuned
    gc.collect()
    return rows


def train_final(fine_params, X_train, y_train):
    print("\n[6/6] Final training on ALL training data...")
    model = create_model(**fine_params)
    start = time.time()
    model.fit(X_train, y_train)
    print(f"Training time: {(time.time()-start)/60:.2f} minutes")
    return model


def evaluate_final(model, X_test, y_test, t_minor, t_major, scored_on):
    print("\nPredicting ALL test rows...")
    prob = probabilities(model, X_test)
    pred_argmax = decide(prob)
    pred = decide(prob, t_minor, t_major)

    rows = [{"Stage": "Final model (all train rows)", "Scored on": scored_on,
             **metrics(y_test, pred_argmax, prob)}]
    if t_minor is not None:
        rows.append({"Stage": "Final model + thresholds", "Scored on": scored_on,
                     **metrics(y_test, pred, prob)})
    return pred, rows, prob


# RESULTS
def print_results(results, y_test, test_pred, fine_params, t_minor, t_major):
    df = pd.DataFrame(results)

    def get_row(stage):
        row = df[df["Stage"] == stage]
        return row.iloc[0] if not row.empty else None

    baseline = get_row("Baseline (80k rows)")

    optimized = get_row("Tuned + thresholds (80k rows)")
    if optimized is None:
        optimized = get_row("Tuned (80k rows)")

    final = get_row("Final model + thresholds")
    if final is None:
        final = get_row("Final model (all train rows)")

    rows = []
    for name, result in [("Baseline", baseline), ("Optimized", optimized), ("Final Model", final)]:
        if result is not None:
            rows.append({"Model": name, **{m: result[m] for m in
                ["Accuracy", "Precision", "Recall", "Macro F1", "Weighted F1", "ROC AUC"]}})

    comparison = pd.DataFrame(rows)
    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nBest Parameters:", fine_params)

    if t_minor is not None:
        print(f"Minor Threshold: {t_minor:.3f} | Major Threshold: {t_major:.3f}")

    print("\nFINAL TEST CLASSIFICATION REPORT")
    print(classification_report(y_test, test_pred, labels=CLASSES,
                                target_names=[TARGET_NAMES[i] for i in CLASSES],
                                zero_division=0))
    return comparison


def save_results(model, comparison, X_train, y_test, test_pred, test_prob,
                 fine_params, t_minor, t_major):
    OUT.mkdir(parents=True, exist_ok=True)
    names = [TARGET_NAMES[i] for i in CLASSES]

    joblib.dump(model, OUT / "logistic_regression_model.joblib", compress=3)

    summary = comparison.copy()
    summary["F1"] = summary["Macro F1"]
    summary["F1 weighted"] = summary["Weighted F1"]
    summary.to_csv(OUT / "model_comparison.csv", index=False)
    summary.to_csv(OUT / "lr_results_summary.csv", index=False)

    pd.DataFrame([metrics(y_test, test_pred, test_prob)]).to_csv(
        OUT / "test_metrics.csv", index=False
    )

    cm = pd.DataFrame(confusion_matrix(y_test, test_pred, labels=CLASSES),
                      index=[f"Actual_{n}" for n in names],
                      columns=[f"Pred_{n}" for n in names])
    cm.to_csv(OUT / "confusion_matrix.csv")
    cm.to_csv(OUT / "lr_confusion_final.csv")

    report = classification_report(
        y_test, test_pred, labels=CLASSES,
        target_names=names, zero_division=0
    )
    with open(OUT / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    features = list(X_train.columns) if hasattr(X_train, "columns") else [
        f"Feature_{i}" for i in range(X_train.shape[1])
    ]
    pd.DataFrame({
        "Feature": features,
        "Importance": np.mean(np.abs(model.coef_), axis=0)
    }).sort_values("Importance", ascending=False).to_csv(
        OUT / "feature_importance.csv", index=False
    )

    with open(OUT / "best_parameters.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_parameters": fine_params,
            "minor_threshold": t_minor,
            "major_threshold": t_major,
            "objective": OBJECTIVE,
            "max_iter": MAX_ITER,
            "tolerance": TOL
        }, f, indent=4)

    # CHARTS
    # 1. Confusion Matrix
    plt.figure(figsize=(7, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title("Logistic Regression - Confusion Matrix")
    plt.colorbar()
    plt.xticks(range(3), names, rotation=20)
    plt.yticks(range(3), names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(3):
        for j in range(3):
            plt.text(j, i, f"{cm.iloc[i, j]:,}",
                     ha="center", va="center")

    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=300)
    plt.close()

    # 2. Multi-class ROC Curve (One-vs-Rest)
    y_test_bin = label_binarize(y_test, classes=CLASSES)

    plt.figure(figsize=(8, 6))

    for i, name in enumerate(names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], test_prob[:, i])
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr, tpr,
            label=f"{name} (AUC = {roc_auc:.3f})"
        )

    # Random guessing reference line
    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Logistic Regression - Multi-class ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "roc_curve.png", dpi=300)
    plt.close()

    print("Charts saved: confusion_matrix.png, roc_curve.png")
    print("\nAll results saved to:", OUT)


# MAIN
def main():
    X_train, X_test, y_train, y_test = load_data()
    X_sample, y_sample, X_fit, X_val, y_fit, y_val = make_validation_sample(X_train, y_train)
    val_label, test_label = f"validation ({len(y_val):,})", f"test ({len(y_test):,})"

    results = []
    baseline, rows = run_baseline(X_fit, y_fit, X_val, y_val, val_label)
    results += rows
    best_params, rows = tune_candidates(X_fit, y_fit, X_val, y_val, val_label)
    results += rows
    fine_params, rows = fine_tune(best_params, X_fit, y_fit, X_val, y_val, val_label)
    results += rows

    t_minor, t_major = find_thresholds(fine_params, X_sample, y_sample)
    results += compare_on_test(baseline, fine_params, X_fit, y_fit, X_test,
                               y_test, t_minor, t_major, test_label)

    del baseline, X_sample, X_fit, X_val
    gc.collect()

    final_model = train_final(fine_params, X_train, y_train)
    test_pred, rows, test_prob = evaluate_final(
        final_model, X_test, y_test, t_minor, t_major, test_label
    )
    results += rows

    comparison = print_results(
        results, y_test, test_pred, fine_params, t_minor, t_major
    )
    save_results(final_model, comparison, X_train, y_test, test_pred,
                 test_prob, fine_params, t_minor, t_major)

    print("\nLogistic Regression completed!")


if __name__ == "__main__":
    main()