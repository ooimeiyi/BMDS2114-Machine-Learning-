"""Logistic Regression for accident severity: tuning, threshold search and final test.

Run preprocessing.py first. Flow:
    load data -> validation sample -> baseline -> tuning -> fine-tuning
    -> threshold search -> final training and test -> save results
"""
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from preprocessing import load_split, TARGET_NAMES


# ============================================================
# SETTINGS
# ============================================================
SAMPLE_SIZE = 100_000
MAX_ITER = 300
TOL = 1e-2
BATCH_SIZE = 100_000
THRESHOLD_GRID = np.round(np.arange(0.20, 0.61, 0.025), 3)   # thresholds tried for Minor and for Major
OBJECTIVE = "mean4"        # "mean4" = mean of accuracy, precision, recall, macro F1 | "macro_f1" = macro F1 only
MIN_GAIN = 0.0005          # thresholds are used only if they beat plain argmax by at least this
OUT = Path("results/logistic_regression")

CLASSES = np.array([0, 1, 2])          # 0 = No_Accident, 1 = Minor, 2 = Major
CANDIDATES = [
    {"C": 0.1, "class_weight": None},
    {"C": 1.0, "class_weight": None},
    {"C": 3.0, "class_weight": None},
    {"C": 1.0, "class_weight": "balanced"},
]


# ============================================================
# MODEL AND DECISION RULE
# ============================================================
def create_model(C=1.0, class_weight=None):
    return LogisticRegression(
        solver="saga",
        l1_ratio=0,
        C=C,
        class_weight=class_weight,
        max_iter=MAX_ITER,
        tol=TOL,
        random_state=42
    )


def decide(prob, t_minor=None, t_major=None):
    """
    Turn class probabilities (columns = classes 0, 1, 2) into predictions.
    No thresholds -> plain argmax.
    With thresholds -> Major if P(Major) >= t_major; otherwise Minor if P(Minor) >= t_minor;
    otherwise No_Accident. Lower thresholds find more rare-class cases (recall up, precision down);
    higher thresholds do the opposite.
    """
    if t_minor is None or t_major is None:
        return prob.argmax(axis=1).astype(np.int8)
    major = prob[:, 2] >= t_major
    minor = (~major) & (prob[:, 1] >= t_minor)
    return np.where(major, 2, np.where(minor, 1, 0)).astype(np.int8)


def probabilities(model, X):
    """Class probabilities for many rows, in batches (keeps memory low)."""
    out = np.empty((len(X), 3), dtype=np.float32)
    for start in range(0, len(X), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(X))
        batch = X.iloc[start:end] if hasattr(X, "iloc") else X[start:end]
        out[start:end] = model.predict_proba(batch)
    return out


# ============================================================
# METRICS
# ============================================================
def metrics(y, pred):
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro", zero_division=0),
        "Recall": recall_score(y, pred, average="macro", zero_division=0),
        "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y, pred, average="weighted", zero_division=0)
    }


def objective(m):
    """The number every choice is based on (see OBJECTIVE)."""
    if OBJECTIVE == "macro_f1":
        return m["Macro F1"]
    return float(np.mean([m["Accuracy"], m["Precision"], m["Recall"], m["Macro F1"]]))


def fast_objective(y, pred):
    """Same as objective(metrics(...)) but computed from a confusion matrix, so a grid search is quick."""
    cm = np.bincount(3 * y.astype(np.int64) + pred.astype(np.int64), minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    pred_n, true_n = cm.sum(axis=0), cm.sum(axis=1)
    prec = np.divide(tp, pred_n, out=np.zeros(3), where=pred_n > 0)
    rec = np.divide(tp, true_n, out=np.zeros(3), where=true_n > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(3), where=(prec + rec) > 0)
    m = {"Accuracy": tp.sum() / cm.sum(), "Precision": prec.mean(), "Recall": rec.mean(), "Macro F1": f1.mean()}
    return objective(m)


def search_thresholds(prob, y):
    """
    Try every (Minor, Major) threshold pair on out-of-fold probabilities.
    Returns (t_minor, t_major, score with thresholds, score of plain argmax).
    t_minor and t_major are None when no pair beats plain argmax by MIN_GAIN.
    """
    base = fast_objective(y, decide(prob))
    best_score, best_pair = base, (None, None)
    for t_major in THRESHOLD_GRID:
        for t_minor in THRESHOLD_GRID:
            s = fast_objective(y, decide(prob, t_minor, t_major))
            if s > best_score:
                best_score, best_pair = s, (float(t_minor), float(t_major))
    if best_score < base + MIN_GAIN:
        return None, None, base, base
    return best_pair[0], best_pair[1], best_score, base


# ============================================================
# PIPELINE STEPS
# ============================================================
def load_data():
    print("\n[1/6] Loading data...")
    X_train, X_test, y_train, y_test = load_split()
    y_train = np.asarray(y_train).ravel()
    y_test = np.asarray(y_test).ravel()
    print(f"Train: {len(y_train):,} | Test: {len(y_test):,} | Features: {X_train.shape[1]}")
    return X_train, X_test, y_train, y_test


def make_validation_sample(X_train, y_train):
    """Stratified sample of the TRAINING data, split 80/20 into a fit part and a validation part."""
    print("\n[2/6] Preparing validation data...")
    idx, _ = train_test_split(
        np.arange(len(y_train)),
        train_size=min(SAMPLE_SIZE, len(y_train)),
        stratify=y_train,
        random_state=42
    )
    X_sample = X_train.iloc[idx] if hasattr(X_train, "iloc") else X_train[idx]
    y_sample = y_train[idx]
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_sample, y_sample,
        test_size=0.2,
        stratify=y_sample,
        random_state=42
    )
    return X_sample, y_sample, X_fit, X_val, y_fit, y_val


def run_baseline(X_fit, y_fit, X_val, y_val, scored_on):
    print("\n[3/6] Baseline...")
    model = create_model().fit(X_fit, y_fit)
    assert list(model.classes_) == [0, 1, 2]
    m = metrics(y_val, decide(model.predict_proba(X_val)))
    print("Baseline Macro F1:", round(m["Macro F1"], 4))
    return model, [{"Stage": "Baseline", "Scored on": scored_on, **m}]


def tune_candidates(X_fit, y_fit, X_val, y_val, scored_on):
    print("\n[4/6] Tuning...")
    rows, best_score, best_params = [], -1, None
    for i, params in enumerate(CANDIDATES, 1):
        print(f"Candidate {i}/{len(CANDIDATES)}: {params}")
        model = create_model(**params).fit(X_fit, y_fit)
        m = metrics(y_val, decide(model.predict_proba(X_val)))
        score = objective(m)
        rows.append({"Stage": f"Tuned {i}", "Scored on": scored_on, **m})
        print(f"Score ({OBJECTIVE}): {score:.4f} | Macro F1: {m['Macro F1']:.4f}")
        if score > best_score:
            best_score, best_params = score, params.copy()
        del model
        gc.collect()
    return best_params, rows


def fine_tune(best_params, X_fit, y_fit, X_val, y_val, scored_on):
    """Try C/2, C and C*2 around the best candidate."""
    print("\n[5/6] Fine-tuning...")
    rows, best_score, fine_params = [], -1, best_params.copy()
    for C in sorted({best_params["C"] / 2, best_params["C"], best_params["C"] * 2}):
        model = create_model(C=C, class_weight=best_params["class_weight"]).fit(X_fit, y_fit)
        m = metrics(y_val, decide(model.predict_proba(X_val)))
        score = objective(m)
        rows.append({"Stage": f"Fine C={C}", "Scored on": scored_on, **m})
        print(f"C={C}: score={score:.4f} | Macro F1={m['Macro F1']:.4f}")
        if score > best_score:
            best_score = score
            fine_params = {"C": C, "class_weight": best_params["class_weight"]}
        del model
        gc.collect()
    print("Best parameters:", fine_params)
    return fine_params, rows


def find_thresholds(fine_params, X_sample, y_sample):
    """
    Threshold search on OUT-OF-FOLD probabilities of the whole sample: every row is predicted by a
    model that did not see it, and there are 5x more rows than in the validation split alone.
    """
    print("\nSearching the best thresholds (5-fold out-of-fold probabilities)...")
    oof_prob = cross_val_predict(
        create_model(**fine_params), X_sample, y_sample,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method="predict_proba"
    )
    t_minor, t_major, thr_score, argmax_score = search_thresholds(oof_prob, y_sample)

    if t_minor is None:
        print(f"No threshold pair beat plain argmax by {MIN_GAIN} -> plain argmax is used.")
    else:
        print(f"Best thresholds: Minor >= {t_minor:.3f}, Major >= {t_major:.3f}")
        print(f"Score on out-of-fold rows: plain argmax {argmax_score:.4f} -> thresholds {thr_score:.4f}")
        print(pd.DataFrame({
            "argmax": metrics(y_sample, decide(oof_prob)),
            "thresholds": metrics(y_sample, decide(oof_prob, t_minor, t_major))
        }).T.to_string(float_format=lambda x: f"{x:.4f}"))
    return t_minor, t_major


def compare_on_test(baseline, fine_params, X_fit, y_fit, X_test, y_test, t_minor, t_major, scored_on):
    """
    Models trained on the SAME 80k rows, scored on the SAME test rows: shows what tuning and
    thresholds change, without mixing in more training data.
    """
    print("\nScoring the 80k-row models on the whole test set...")
    tuned_small = create_model(**fine_params).fit(X_fit, y_fit)
    rows = []
    for name, model in (("Baseline (80k rows)", baseline), ("Tuned (80k rows)", tuned_small)):
        prob = probabilities(model, X_test)
        rows.append({"Stage": name, "Scored on": scored_on, **metrics(y_test, decide(prob))})
        if name.startswith("Tuned") and t_minor is not None:
            rows.append({"Stage": "Tuned + thresholds (80k rows)", "Scored on": scored_on,
                         **metrics(y_test, decide(prob, t_minor, t_major))})
    del tuned_small
    gc.collect()
    return rows


def train_final(fine_params, X_train, y_train):
    print("\n[6/6] Final training on ALL training data...")
    model = create_model(**fine_params)
    start = time.time()
    model.fit(X_train, y_train)
    print(f"Training time: {(time.time() - start) / 60:.2f} minutes")
    return model


def evaluate_final(model, X_test, y_test, t_minor, t_major, scored_on):
    """Predict ALL test rows. Returns the final predictions (with thresholds if chosen) and result rows."""
    print("\nPredicting ALL test rows...")
    test_prob = probabilities(model, X_test)
    pred_argmax = decide(test_prob)
    pred = decide(test_prob, t_minor, t_major)       # plain argmax if no thresholds were chosen

    rows = [{"Stage": "Final model (all train rows)", "Scored on": scored_on, **metrics(y_test, pred_argmax)}]
    if t_minor is not None:
        rows.append({"Stage": "Final model + thresholds", "Scored on": scored_on, **metrics(y_test, pred)})
    return pred, rows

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
    for name, result in [
        ("Baseline", baseline),
        ("Optimized", optimized),
        ("Final Model", final)
    ]:
        if result is not None:
            rows.append({
                "Model": name,
                **{m: result[m] for m in
                   ["Accuracy", "Precision", "Recall", "Macro F1", "Weighted F1"]}
            })

    comparison = pd.DataFrame(rows)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("======================================")

    print("\nBest Parameters:", fine_params)
    if t_minor is not None:
        print(f"Minor Threshold: {t_minor:.3f}")
        print(f"Major Threshold: {t_major:.3f}")

    print("\nFINAL TEST CLASSIFICATION REPORT")
    print(classification_report(
        y_test, test_pred,
        labels=CLASSES,
        target_names=[TARGET_NAMES[i] for i in CLASSES],
        zero_division=0
    ))

    return comparison


def save_results(final_model, comparison, X_train, y_test, test_pred,
                 fine_params, t_minor, t_major):

    OUT.mkdir(parents=True, exist_ok=True)
    names = [TARGET_NAMES[i] for i in CLASSES]

    # 1. Save final trained model
    joblib.dump(
        final_model,
        OUT / "logistic_regression_model.joblib",
        compress=3
    )

    # 2. Save model comparison
    summary = comparison.copy()

    # Use XGBoost-style metric names as additional columns
    summary["F1"] = summary["Macro F1"]
    summary["F1 weighted"] = summary["Weighted F1"]

    summary.to_csv(OUT / "model_comparison.csv", index=False)
    summary.to_csv(OUT / "lr_results_summary.csv", index=False)

    # 3. Save final test metrics
    final_metrics = pd.DataFrame([metrics(y_test, test_pred)])
    final_metrics.to_csv(OUT / "test_metrics.csv", index=False)

    # 4. Save final confusion matrix
    cm = confusion_matrix(y_test, test_pred, labels=CLASSES)

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{n}" for n in names],
        columns=[f"Pred_{n}" for n in names]
    )

    cm_df.to_csv(OUT / "confusion_matrix.csv")
    cm_df.to_csv(OUT / "lr_confusion_final.csv")

    # 5. Save classification report
    report = classification_report(
        y_test,
        test_pred,
        labels=CLASSES,
        target_names=names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(OUT / "classification_report.csv")

    # XGBoost-style per-class results
    per_class = report_df.loc[
        names, ["precision", "recall", "f1-score", "support"]
    ].copy()

    per_class["support"] = per_class["support"].astype(int)
    per_class.columns = ["Precision", "Recall", "F1", "Rows"]
    per_class.index.name = "Class"

    per_class.insert(0, "Stage", "Final")
    per_class = per_class.set_index("Stage", append=True).reorder_levels(
        ["Stage", "Class"]
    )

    per_class.to_csv(OUT / "lr_per_class.csv")

    # 6. Save feature importance using absolute coefficients
    features = (
        list(X_train.columns)
        if hasattr(X_train, "columns")
        else [f"Feature_{i}" for i in range(X_train.shape[1])]
    )

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": np.mean(np.abs(final_model.coef_), axis=0)
    }).sort_values("Importance", ascending=False)

    importance.to_csv(OUT / "feature_importance.csv", index=False)

    # 7. Save best parameters and thresholds
    with open(OUT / "best_parameters.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_parameters": fine_params,
            "minor_threshold": t_minor,
            "major_threshold": t_major,
            "decision_rule": (
                "Major if P(Major) >= major_threshold; "
                "else Minor if P(Minor) >= minor_threshold; "
                "else No_Accident. Null thresholds = plain argmax."
            ),
            "objective": OBJECTIVE,
            "max_iter": MAX_ITER,
            "tolerance": TOL
        }, f, indent=4)

    print("\nAll Logistic Regression results saved to:", OUT)

# ============================================================
# MAIN
# ============================================================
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
    results += compare_on_test(baseline, fine_params, X_fit, y_fit, X_test, y_test, t_minor, t_major, test_label)
    del baseline, X_sample, X_fit, X_val
    gc.collect()

    final_model = train_final(fine_params, X_train, y_train)
    test_pred, rows = evaluate_final(final_model, X_test, y_test, t_minor, t_major, test_label)
    results += rows

    comparison = print_results(
    results, y_test, test_pred, fine_params, t_minor, t_major
    )
    save_results(final_model, comparison, X_train, y_test, test_pred, fine_params, t_minor, t_major)

    print("\nLogistic Regression completed!")
    print("Results saved in:", OUT)


if __name__ == "__main__":
    main()