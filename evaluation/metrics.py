"""
evaluation/metrics.py — Evaluation metrics for the JFPD.4 pipeline.

Per the literature review methodology (§2): accuracy is explicitly EXCLUDED
as a primary metric due to severe class imbalance (Chen et al. 2025; Papasavva 2025).

Primary metrics:
  - AUC-PR  (area under precision-recall curve) — most informative under imbalance
  - F1-Score (harmonic mean of precision and recall, fraud class)
  - Recall   (sensitivity / true positive rate — critical for fraud detection)
  - MCC      (Matthews Correlation Coefficient — handles imbalance correctly)

Secondary metrics (for completeness):
  - AUC-ROC
  - Precision

All results are stored in a standardised dict and can be serialised to CSV/JSON.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

logger = logging.getLogger(__name__)




def evaluate_model(
    y_true:     np.ndarray,
    y_pred:     np.ndarray,
    y_prob:     np.ndarray,
    model_name: str = "",
    verbose:    bool = True,
) -> Dict:
 
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    # Primary metrics (no accuracy)
    aucpr     = average_precision_score(y_true, y_prob)
    f1        = f1_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    mcc       = matthews_corrcoef(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)

    # Secondary metrics
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc_auc = 0.0

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    n_fraud_detected = int(tp)
    n_fraud_total    = int(y_true.sum())
    n_false_alerts   = int(fp)

    metrics = {
        "model_name":       model_name,
        "aucpr":            round(float(aucpr), 4),
        "f1":               round(float(f1), 4),
        "recall":           round(float(recall), 4),
        "mcc":              round(float(mcc), 4),
        "precision":        round(float(precision), 4),
        "roc_auc":          round(float(roc_auc), 4),
        "tp":               int(tp),
        "fp":               int(fp),
        "fn":               int(fn),
        "tn":               int(tn),
        "n_fraud_detected": n_fraud_detected,
        "n_fraud_total":    n_fraud_total,
        "n_false_alerts":   n_false_alerts,
    }

    if verbose:
        logger.info(
            "\n%s\n  AUC-PR=%.4f | F1=%.4f | Recall=%.4f | MCC=%.4f | "
            "Precision=%.4f | AUC-ROC=%.4f\n"
            "  Detected %d/%d fraud cases | %d false alerts",
            f"{'─'*60}\n  Model: {model_name}" if model_name else "─"*60,
            aucpr, f1, recall, mcc, precision, roc_auc,
            n_fraud_detected, n_fraud_total, n_false_alerts,
        )

    return metrics




def compute_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "",
) -> pd.DataFrame:
    """Compute precision-recall curve points for plotting."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    df = pd.DataFrame({
        "precision": precision[:-1],
        "recall":    recall[:-1],
        "threshold": thresholds,
        "model":     model_name,
    })
    return df




def compare_models(
    results: List[Dict],
    sort_by: str = "aucpr",
) -> pd.DataFrame:
    """
    Create a formatted comparison table from a list of evaluate_model() dicts.

    Columns: model_name, aucpr, f1, recall, mcc, precision, roc_auc
    Sorted by primary metric (AUC-PR by default).
    """
    cols = ["model_name", "aucpr", "f1", "recall", "mcc", "precision", "roc_auc",
            "n_fraud_detected", "n_fraud_total", "n_false_alerts"]
    df = pd.DataFrame(results)

    # Keep only existing columns
    df = df[[c for c in cols if c in df.columns]]

    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False).reset_index(drop=True)

    return df




def wilcoxon_significance(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    model_a:  str = "A",
    model_b:  str = "B",
    alpha:    float = 0.05,
) -> Dict:
    """
    Wilcoxon signed-rank test to assess whether model A is significantly
    better than model B across cross-validation folds.
    Per the dissertation methodology, results must be statistically tested.
    """
    from scipy.stats import wilcoxon

    try:
        stat, p_value = wilcoxon(scores_a, scores_b, alternative="greater")
        significant   = bool(p_value < alpha)
        result = {
            "model_a":     model_a,
            "model_b":     model_b,
            "statistic":   round(float(stat), 4),
            "p_value":     round(float(p_value), 6),
            "significant": significant,
            "alpha":       alpha,
        }
        logger.info(
            "Wilcoxon: %s vs %s | stat=%.4f, p=%.6f | significant=%s",
            model_a, model_b, stat, p_value, significant,
        )
        return result
    except Exception as exc:
        logger.error("Wilcoxon test failed: %s", exc)
        return {"error": str(exc)}




def proxy_compliance_check(
    feature_names: List[str],
    shap_values:   Optional[np.ndarray] = None,
    protected_proxies: List[str] = cfg.PROTECTED_PROXIES,
) -> pd.DataFrame:
 
    violations = []

    for feat in feature_names:
        is_proxy = any(p.lower() in feat.lower() for p in protected_proxies)
        shap_importance = None

        if shap_values is not None and is_proxy:
            feat_idx = feature_names.index(feat) if feat in feature_names else -1
            if feat_idx >= 0:
                shap_importance = float(np.abs(shap_values[:, feat_idx]).mean())

        if is_proxy:
            violations.append({
                "feature":          feat,
                "proxy_flag":       True,
                "shap_importance":  shap_importance,
                "action_required":  "REVIEW — potential protected-attribute proxy",
            })

    report = pd.DataFrame(violations)
    if report.empty:
        logger.info("Proxy compliance check: PASSED — no protected proxy features detected.")
    else:
        logger.warning("Proxy compliance check: %d potential proxy features detected!\n%s",
                       len(report), report.to_string())
    return report




def save_metrics(
    metrics_list: List[Dict],
    path: Optional[Path] = None,
    name: str = "model_comparison",
) -> Path:
    """Save a list of metric dicts to CSV."""
    if path is None:
        path = cfg.REPORTS_DIR / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df = compare_models(metrics_list)
    df.to_csv(path, index=False)
    logger.info("Metrics saved to %s", path)
    return path




def evaluate_by_source(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    source_labels: np.ndarray,
    model_name: str = "",
) -> List[Dict]:
    
    y_true  = np.asarray(y_true)
    y_pred  = np.asarray(y_pred)
    y_prob  = np.asarray(y_prob)
    sources = np.asarray(source_labels)

    unique_sources = sorted(set(sources))
    results: List[Dict] = []

    logger.info(
        "─── Disaggregated evaluation (%s) — %d cohorts: %s ───",
        model_name, len(unique_sources), unique_sources,
    )

    for src in unique_sources:
        mask = sources == src
        n    = int(mask.sum())
        yt   = y_true[mask]
        yp   = y_pred[mask]
        ypr  = y_prob[mask]

        if len(np.unique(yt)) < 2:
         
            n_flagged        = int(yp.sum())
            detection_rate   = float(n_flagged) / n if n > 0 else 0.0
            mean_score       = float(ypr.mean()) if len(ypr) > 0 else 0.0
            label = f"{model_name}  [{src}]" if model_name else src
            logger.info(
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n"
                "  Model: %s\n"
                "  Fraud-only cohort (n=%d) \u2014 AUC-PR not applicable.\n"
                "  Detection rate=%.4f | Mean score=%.4f | Flagged %d/%d",
                label, n, detection_rate, mean_score, n_flagged, n,
            )
            results.append({
                "model_name":      label,
                "cohort":          src,
                "n_cohort":        n,
                "detection_rate":  round(detection_rate, 4),
                "mean_score":      round(mean_score, 4),
                "n_flagged":       n_flagged,
                "n_fraud_total":   n,
                # Metrics requiring both classes are not computable
                "aucpr":           None,
                "f1":              None,
                "recall":          round(detection_rate, 4),  # recall = detection rate when all are fraud
                "precision":       None,
                "mcc":             None,
                "roc_auc":         None,
                "n_fraud_detected": n_flagged,
                "n_false_alerts":  0,
            })
            continue

        label = f"{model_name}  [{src}]" if model_name else src
        m = evaluate_model(yt, yp, ypr, model_name=label, verbose=True)
        m["cohort"]   = src
        m["n_cohort"] = n
        results.append(m)

    return results



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    n = 1000

    # Simulate imbalanced classification output
    y_true = np.random.choice([0, 1], size=n, p=[0.97, 0.03])
    y_prob = np.where(y_true == 1,
                      np.random.beta(5, 2, n),
                      np.random.beta(1, 5, n))
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = evaluate_model(y_true, y_pred, y_prob, model_name="Demo")
    print("\nMetrics dict:", metrics)

    pr_df = compute_pr_curve(y_true, y_prob, "Demo")
    print(f"\nPR curve: {len(pr_df)} points")

    proxy_report = proxy_compliance_check(
        feature_names=["txn_amt", "AGE", "SEX_encoded", "device_fp"],
    )
    print("\nProxy check:\n", proxy_report)

    print("\nMetrics module OK.")
