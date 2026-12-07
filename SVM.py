"""Train and compare baseline and fine-tuned approximate RBF-kernel SVMs.

An exact kernel SVM cannot be fitted on 8 million rows, so this script uses the
standard large-scale approximation: a Nystroem map approximates the RBF kernel
with a fixed number of components, and a linear SVM (hinge loss, trained with
stochastic gradient descent) is fitted on the mapped features. Training streams
through ALL training rows in batches and the model is scored on the full
held-out test split. Hyperparameters are chosen by a randomized search on a
stratified subsample of the training split. Inputs come from preprocessing.py.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, auc)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

import matplotlib
matplotlib.use("Agg")          # headless: no display needed on the server
import matplotlib.pyplot as plt

from preprocessing import TARGET_NAMES, load_split

HERE = Path(__file__).resolve().parent
RESULT_DIR = HERE / "results" / "svm"
RANDOM_STATE = 42
FIT_ROWS = None          # None = train on every training row
EVAL_ROWS = None         # None = evaluate on every test row
TUNE_ROWS = 100_000      # stratified training subsample for CV and the search
NYSTROEM_ROWS = 20_000   # rows used to choose the kernel basis points
N_COMPONENTS = 300       # size of the kernel approximation
EPOCHS = 3               # passes over the training rows in the final fits
BATCH_ROWS = 50_000      # rows per partial_fit call and per prediction batch
CV_FOLDS = 3
N_ITER = 12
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


def take(X, y, idx, n_total):
    """Avoid copying the full array when every row is used."""
    if len(idx) == n_total:
        return X, y
    return X[idx], y[idx]


def balanced_weights(y):
    """Class weights as a dict (partial_fit does not accept the string 'balanced')."""
    counts = np.bincount(y, minlength=len(LABELS))
    return {label: len(y) / (len(LABELS) * counts[label]) for label in LABELS}


def make_sgd(alpha, class_weight):
    # alpha acts like 1 / (C * n_rows): the regularization of a standard SVM.
    return SGDClassifier(loss="hinge", alpha=alpha, class_weight=class_weight,
                         average=True, max_iter=30, tol=1e-3,
                         random_state=RANDOM_STATE, n_jobs=-1)


def make_pipeline(gamma, alpha, class_weight):
    return Pipeline([
        ("nystroem", Nystroem(kernel="rbf", gamma=gamma, n_components=N_COMPONENTS,
                              random_state=RANDOM_STATE)),
        ("svm", make_sgd(alpha, class_weight)),
    ])


def fit_streaming(gamma, alpha, class_weight, X, y, X_basis):
    """Fit Nystroem on a small sample, then stream every row through partial_fit."""
    nystroem = Nystroem(kernel="rbf", gamma=gamma, n_components=N_COMPONENTS,
                        random_state=RANDOM_STATE).fit(X_basis)
    if class_weight == "balanced":
        class_weight = balanced_weights(y)
    clf = make_sgd(alpha, class_weight)
    rng = np.random.default_rng(RANDOM_STATE)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(y))
        for start in range(0, len(y), BATCH_ROWS):
            idx = order[start:start + BATCH_ROWS]
            clf.partial_fit(nystroem.transform(X[idx]), y[idx], classes=LABELS)
        print(f"  epoch {epoch + 1}/{EPOCHS} done", flush=True)
    return Pipeline([("nystroem", nystroem), ("svm", clf)])


def decision_in_batches(model, X):
    parts = [model.decision_function(X[s:s + BATCH_ROWS])
             for s in range(0, len(X), BATCH_ROWS)]
    return np.vstack(parts)


def score_model(model, X, y):
    start = time.time()
    scores = decision_in_batches(model, X)
    pred = np.asarray(LABELS)[scores.argmax(axis=1)]
    predict_seconds = time.time() - start
    metrics = {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "F1": f1_score(y, pred, average="macro", zero_division=0),
        "F1 weighted": f1_score(y, pred, average="weighted", zero_division=0),
        # AUC from SVM decision scores (ranking), not calibrated probabilities
        "ROC AUC": roc_auc_score(label_binarize(y, classes=LABELS), scores,
                                 average="macro"),
    }
    table = pd.DataFrame(classification_report(
        y, pred, labels=LABELS, target_names=NAMES,
        output_dict=True, zero_division=0)).T.loc[NAMES,
        ["precision", "recall", "f1-score", "support"]]
    table["support"] = table["support"].astype(int)
    table = table.rename(columns={"precision": "Precision", "recall": "Recall",
                                  "f1-score": "F1", "support": "Rows"})
    return metrics, pred, table, predict_seconds


def evaluate_version(name, model, cv_score, fit_seconds, X_fit, y_fit,
                     X_eval, y_eval, X_check, y_check):
    metrics, pred, per_class, predict_seconds = score_model(model, X_eval, y_eval)
    train_f1 = f1_score(y_check, model.predict(X_check), average="macro")
    row = {"Model": name, **metrics,
           "Major recall": float(per_class.loc[TARGET_NAMES[2], "Recall"]),
           "CV F1": cv_score, "Train F1": train_f1,
           "Train-test F1 gap": train_f1 - metrics["F1"],
           "Training rows": len(y_fit), "Evaluation rows": len(y_eval),
           "fit seconds": fit_seconds, "prediction seconds": predict_seconds}
    print(f"[{name}] test macro F1 {metrics['F1']:.4f}, accuracy {metrics['Accuracy']:.4f}, "
          f"Major recall {row['Major recall']:.4f}", flush=True)
    return row, pred, per_class


def plot_confusion(cm, title, path):
    """Save a labelled confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(NAMES)))
    ax.set_yticks(range(len(NAMES)))
    ax.set_xticklabels(NAMES, rotation=30, ha="right")
    ax.set_yticklabels(NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(scores, y, title, path):
    """One-vs-rest ROC from SVM decision scores (not calibrated probabilities)."""
    y_bin = label_binarize(y, classes=LABELS)
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, name in enumerate(NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], scores[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    X_train, X_test, y_train, y_test = load_split()
    y_train, y_test = y_train.to_numpy(dtype=int), y_test.to_numpy(dtype=int)
    feature_names = [str(c) for c in X_train.columns]   # saved so the UI can order columns
    X_train = X_train.to_numpy(dtype=np.float32)   # rebinding frees the DataFrame
    X_test = X_test.to_numpy(dtype=np.float32)

    X_fit, y_fit = take(X_train, y_train, stratified_rows(y_train, FIT_ROWS), len(y_train))
    X_eval, y_eval = take(X_test, y_test, stratified_rows(y_test, EVAL_ROWS), len(y_test))
    tune_idx = stratified_rows(y_fit, TUNE_ROWS)
    X_tune, y_tune = X_fit[tune_idx], y_fit[tune_idx]
    X_basis = X_fit[stratified_rows(y_fit, NYSTROEM_ROWS)]
    n_fit, n_tune = len(y_fit), len(y_tune)
    print(f"Training rows: {n_fit:,} of {len(y_train):,}; tuning rows: {n_tune:,}; "
          f"evaluation rows: {len(y_eval):,} of {len(y_test):,}; "
          f"kernel components: {N_COMPONENTS}", flush=True)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    # Same idea as gamma="scale" in an exact SVM
    gamma_scale = float(1.0 / (X_basis.shape[1] * X_basis.astype(np.float64).var()))

    # 1) Baseline: C = 1 and gamma = "scale". alpha = 1 / (C * rows) keeps C comparable
    #    between the 100k-row CV fits and the full-data fit.
    print("[baseline] Cross-validating fixed parameters", flush=True)
    baseline_cv = float(cross_val_score(
        make_pipeline(gamma_scale, 1.0 / n_tune, None), X_tune, y_tune,
        cv=cv, scoring="f1_macro", error_score="raise").mean())
    print("[baseline] Fitting on all training rows", flush=True)
    start = time.time()
    baseline = fit_streaming(gamma_scale, 1.0 / n_fit, None, X_fit, y_fit, X_basis)
    baseline_fit_seconds = time.time() - start

    # 2) Randomized search on the subsample (alpha range here corresponds to C of about 0.1 - 100)
    print("[tuned] Randomized search", flush=True)
    search = RandomizedSearchCV(
        make_pipeline(gamma_scale, 1.0 / n_tune, None),
        param_distributions={"nystroem__gamma": loguniform(1e-3, 1.0),
                             "svm__alpha": loguniform(1e-2 / n_tune, 10.0 / n_tune),
                             "svm__class_weight": [None, "balanced"]},
        n_iter=N_ITER, scoring="f1_macro", cv=cv, refit=False,
        n_jobs=1, random_state=RANDOM_STATE, error_score="raise", verbose=1,
    ).fit(X_tune, y_tune)
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
        RESULT_DIR / "svm_search_results.csv", index=False)
    best = dict(search.best_params_)
    tuned_cv = float(search.best_score_)
    print(f"[tuned] best parameters: {best} (CV macro F1 {tuned_cv:.4f})", flush=True)

    # 3) Fine-tuned model on all rows. Scale alpha by n_tune / n_fit to keep the same C.
    tuned_alpha = best["svm__alpha"] * n_tune / n_fit
    print("[tuned] Fitting on all training rows", flush=True)
    start = time.time()
    tuned = fit_streaming(best["nystroem__gamma"], tuned_alpha,
                          best["svm__class_weight"], X_fit, y_fit, X_basis)
    tuned_fit_seconds = time.time() - start

    # 4) Evaluate both on the full test split and save
    check_idx = stratified_rows(y_fit, TUNE_ROWS)
    X_check, y_check = X_fit[check_idx], y_fit[check_idx]
    rows, preds, tables = [], {}, {}
    model_lookup = {"Baseline": baseline, "Fine tuned": tuned}
    for name, model, cv_score, seconds in [
            ("Baseline", baseline, baseline_cv, baseline_fit_seconds),
            ("Fine tuned", tuned, tuned_cv, tuned_fit_seconds)]:
        row, pred, table = evaluate_version(name, model, cv_score, seconds, X_fit,
                                            y_fit, X_eval, y_eval, X_check, y_check)
        rows.append(row)
        preds[name], tables[name] = pred, table

    # 5) Save visualisations (confusion matrix + ROC) per stage.
    #    Filenames are stable so the UI / report can pick them up.
    for name, pred in preds.items():
        slug = name.lower().replace(" ", "_")          # "baseline" / "fine_tuned"
        plot_confusion(
            confusion_matrix(y_eval, pred, labels=LABELS),
            f"{name} - confusion matrix",
            RESULT_DIR / f"{slug}_confusion_matrix.png",
        )
        plot_roc(
            decision_in_batches(model_lookup[name], X_eval),
            y_eval,
            f"{name} - ROC (one-vs-rest)",
            RESULT_DIR / f"{slug}_roc_curve.png",
        )
        print(f"[{name}] saved confusion matrix and ROC to {RESULT_DIR}", flush=True)

    summary = pd.DataFrame(rows).round(4)
    summary.to_csv(RESULT_DIR / "svm_results_summary.csv", index=False)
    pd.concat(tables, names=["Stage", "Class"]).to_csv(RESULT_DIR / "svm_per_class.csv")
    pd.concat({name: pd.DataFrame(confusion_matrix(y_eval, pred, labels=LABELS),
                                  index=NAMES, columns=NAMES)
               for name, pred in preds.items()}).to_csv(RESULT_DIR / "svm_confusion.csv")
    joblib.dump(baseline, RESULT_DIR / "svm_baseline.joblib", compress=3)
    joblib.dump(tuned, RESULT_DIR / "svm_fine_tuned.joblib", compress=3)
    (RESULT_DIR / "svm_feature_names.json").write_text(json.dumps(feature_names), encoding="utf-8")

    text = ("Approximate RBF-kernel SVM (Nystroem + linear SVM trained with SGD)\n\n"
            f"Training rows: {n_fit:,} of {len(y_train):,} (all rows streamed in batches of "
            f"{BATCH_ROWS:,}, {EPOCHS} epochs)\n"
            f"Evaluation rows: {len(y_eval):,} of {len(y_test):,} held-out test rows\n"
            f"Kernel approximation: {N_COMPONENTS} Nystroem components fitted on "
            f"{len(X_basis):,} rows\n"
            f"Search: {N_ITER} candidates, {CV_FOLDS}-fold CV on {n_tune:,} rows, scoring=f1_macro\n"
            f"Baseline: C=1, gamma=scale ({gamma_scale:.5f})\n"
            f"Best parameters (search scale): {best}\n"
            f"Fine-tuned alpha used on all rows: {tuned_alpha:.3e}\n"
            "This is an approximation of an exact RBF-SVM, not the exact model. ROC AUC uses "
            "SVM decision scores (one-vs-rest), not calibrated probabilities.\n"
            "CV F1 comes from the tuning subsample, so it is not directly comparable with test F1.\n\n"
            + summary.to_string(index=False)
            + f"\n\nTotal run time: {(time.time() - started) / 60:.1f} min\n")
    (RESULT_DIR / "svm_report.txt").write_text(text, encoding="utf-8")
    print("\n" + summary.to_string(index=False))
    print(f"Saved SVM models and results to {RESULT_DIR}")


if __name__ == "__main__":
    main()