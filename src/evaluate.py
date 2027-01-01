"""
evaluate.py - Evaluate Decision Tree vs Random Forest and pick the deployed model.

IMPORTANT: models are scored on the FULL natural held-out test set (about 0.13 %
fraud), not on a re-balanced sample, so precision reflects real-world behaviour.

Outputs:
  reports/metrics.json, reports/model_comparison.csv, reports/feature_importance.csv
  models/best_model.pkl
Best-model rule: among models with precision >= 0.80 take the highest recall,
ties broken by precision, then F1.  If none qualifies, best F1.
"""
import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import (BEST_MODEL_PKL, BOOTSTRAP_N, CV_FOLDS, FEATURE_IMP_CSV, METRICS_JSON,
                    MODEL_COMP_CSV, RANDOM_STATE, REPORTS_DIR)

logger = logging.getLogger(__name__)


def evaluate_model(name, model, X, y) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    res = {
        "name": name,
        "accuracy": round(float((y_pred == y).mean()), 5),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y, y_proba)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_proba)), 4),
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y)), "n_fraud": int(y.sum()),
    }
    logger.info("  %-13s P=%.4f R=%.4f F1=%.4f PR-AUC=%.4f", name, res["precision"], res["recall"], res["f1"], res["pr_auc"])
    return res


def cross_validate_model(model, X, y, max_rows: int = 20_000) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    if len(y) > max_rows:
        fi, li = np.where(y == 1)[0], np.where(y == 0)[0]
        nf = min(len(fi), max_rows // 4)
        idx = np.concatenate([rng.choice(fi, nf, replace=False), rng.choice(li, max_rows - nf, replace=False)])
        X, y = X[idx], y[idx]
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv = cross_validate(model, X, y, cv=skf, scoring=["precision", "recall", "f1"], n_jobs=-1)
    return {f"cv_{k[5:]}": round(float(np.mean(v)), 4) for k, v in cv.items() if k.startswith("test_")}


def bootstrap_ci(cm, n: int = BOOTSTRAP_N) -> dict:
    """95 % bootstrap CI for precision / recall by resampling the confusion-matrix cells."""
    (tn, fp), (fn, tp) = cm
    total = tn + fp + fn + tp
    rng = np.random.default_rng(RANDOM_STATE)
    draws = rng.multinomial(total, np.array([tn, fp, fn, tp]) / total, size=n)
    tn_, fp_, fn_, tp_ = draws.T
    rec = tp_ / np.maximum(tp_ + fn_, 1)
    pre = tp_ / np.maximum(tp_ + fp_, 1)
    ci = lambda a: [round(float(v), 4) for v in np.percentile(a, [2.5, 97.5])]
    return {"bootstrap_recall_ci95": ci(rec), "bootstrap_precision_ci95": ci(pre)}


def choose_best(rows: list):
    df = pd.DataFrame(rows)
    ok = df[df["precision"] >= 0.80]
    if len(ok):
        best = ok.sort_values(["recall", "precision", "f1"], ascending=False).iloc[0]
        return best["name"], "highest recall @ precision >= 0.80 (ties: precision, then F1)"
    return df.sort_values("f1", ascending=False).iloc[0]["name"], "best F1 (no model reached precision >= 0.80)"


def run_evaluation(models: dict, data: dict) -> dict:
    X_te, y_te = data["X_test_full"], data["y_test_full"]
    logger.info("EVALUATION on full natural test set: n=%d, fraud=%d (%.3f%%)", len(y_te), y_te.sum(), 100 * y_te.mean())
    metrics, rows = {}, []
    for name, model in models.items():
        m = evaluate_model(name, model, X_te, y_te)
        if "X_train_sample" in data:
            m.update(cross_validate_model(model, data["X_train_sample"], data["y_train_sample"]))
        metrics[name] = m
        rows.append(m)

    best_name, how = choose_best(rows)
    metrics[best_name].update(bootstrap_ci(metrics[best_name]["confusion_matrix"]))
    metrics[best_name]["is_best"] = True
    logger.info("Deployed model: %s  (%s)", best_name, how)

    joblib.dump(models[best_name], BEST_MODEL_PKL)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_JSON, "w") as f:
        json.dump({"best_model": best_name, "selection_method": how,
                   "evaluation_set": "full natural held-out test set (stratified 20 %)", "models": metrics}, f, indent=2)
    pd.DataFrame(rows).drop(columns=["confusion_matrix"]).to_csv(MODEL_COMP_CSV, index=False)
    imp = pd.DataFrame({"feature": data["features"],
                        **{n: getattr(m, "feature_importances_") for n, m in models.items()}})
    imp.sort_values("RandomForest", ascending=False).to_csv(FEATURE_IMP_CSV, index=False)
    logger.info("Reports written to %s", REPORTS_DIR)
    return metrics
