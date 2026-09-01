"""
src/explainability/shap_analysis.py — SHAP explainability for all tabular models.

Per lit review §9 (Almalki & Masud 2025; Vallarino 2025) and FCA Consumer Duty:
  - SHAP values are computed for ALL tabular models (LR, RF, XGBoost, LightGBM)
  - Global explanations: summary plots, feature importance rankings
  - Local explanations: waterfall plots for individual flagged identities
  - SIRS component attribution: which component drove the composite score

Additionally implements the novel 'manufactured normality' explainability challenge
(lit review §9, Gap 4): explaining why a record was flagged for being TOO coherent,
rather than anomalous in the traditional sense.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/script use

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)




def compute_shap_values(
    model,
    X:          pd.DataFrame,
    model_type: str  = "tree",   # "tree" | "linear" | "kernel"
    n_samples:  int  = cfg.SHAP_SAMPLE_SIZE,
    random_state: int = cfg.RANDOM_STATE,
) -> Tuple[np.ndarray, object]:
    import shap

    X_clean = X.fillna(0)

    if model_type == "tree":
        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        shap_vals = explainer.shap_values(X_clean)
        # Normalise output across SHAP versions:
        #   Old API  → list of 2 arrays [class0, class1]
        #   New API  → single ndarray (n_samples, n_features)   [binary LightGBM]
        #             or ndarray (n_samples, n_features, n_classes) [RF / multi-class]
        if isinstance(shap_vals, list):
            if len(shap_vals) == 2:
                shap_vals = shap_vals[1]          # binary: take fraud class
            elif len(shap_vals) == 1:
                shap_vals = shap_vals[0]          # LightGBM binary single-array form
        elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]        # (n_samples, n_features, n_classes) → fraud class

    elif model_type == "linear":
        # Extract the underlying estimator from a Pipeline if necessary
        if hasattr(model, "named_steps"):
            scaler  = model.named_steps.get("scaler")
            lr_est  = model.named_steps.get("lr")
            X_scaled = scaler.transform(X_clean) if scaler else X_clean.values
            # Use explicit masker instead of deprecated feature_perturbation kwarg
            masker    = shap.maskers.Independent(X_scaled, max_samples=100)
            explainer = shap.LinearExplainer(lr_est, masker)
            shap_vals = explainer.shap_values(X_scaled)
        else:
            masker    = shap.maskers.Independent(X_clean, max_samples=100)
            explainer = shap.LinearExplainer(model, masker)
            shap_vals = explainer.shap_values(X_clean)

    else:
        # KernelExplainer — model-agnostic but slow; sample background data
        np.random.seed(random_state)
        background  = X_clean.sample(min(n_samples, len(X_clean)),
                                      random_state=random_state)
        predict_fn  = (model.predict_proba
                       if hasattr(model, "predict_proba")
                       else model.predict)

        def fraud_proba(x):
            p = predict_fn(x)
            return p[:, 1] if p.ndim == 2 else p

        explainer = shap.KernelExplainer(fraud_proba, background)
        shap_vals = explainer.shap_values(X_clean, nsamples=100)

    logger.info("SHAP values computed: shape=%s", np.shape(shap_vals))
    return shap_vals, explainer




def plot_shap_summary(
    shap_values:   np.ndarray,
    X:             pd.DataFrame,
    model_name:    str = "",
    max_display:   int = cfg.SHAP_MAX_DISPLAY,
    save_path:     Optional[Path] = None,
) -> None:
    """
    Generate a SHAP beeswarm summary plot (global feature importance).
    Shows both direction and magnitude of feature influence.
    """
    import shap

    fig, ax = plt.subplots(figsize=(10, max_display * 0.35 + 2))
    shap.summary_plot(shap_values, X.fillna(0), max_display=max_display,
                      show=False, plot_type="dot")
    plt.title(f"SHAP Summary — {model_name}", fontsize=14, pad=15)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("SHAP summary plot saved to %s", save_path)
    plt.close()


def get_shap_feature_importance(
    shap_values: np.ndarray,
    feature_names: List[str],
    top_n: int = cfg.TOP_FEATURES_N,
) -> pd.DataFrame:
    """
    Extract global SHAP feature importances (mean |SHAP value| per feature).
    Returns sorted DataFrame suitable for the dissertation results table.
    """
    importance = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "feature":          feature_names,
        "mean_abs_shap":    importance,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    logger.info("Top %d SHAP features:\n%s", top_n, df.head(top_n).to_string())
    return df




def plot_shap_waterfall(
    explainer,
    shap_values:   np.ndarray,
    X:             pd.DataFrame,
    record_idx:    int,
    model_name:    str = "",
    save_path:     Optional[Path] = None,
) -> str:
    """
    Generate a SHAP waterfall plot for a single flagged identity.
    Produces the per-record audit trail required by FCA Consumer Duty.
    """
    import shap

    expected_value = (explainer.expected_value[1]
                      if isinstance(explainer.expected_value, (list, np.ndarray))
                      else explainer.expected_value)

    explanation = shap.Explanation(
        values    = shap_values[record_idx],
        base_values = expected_value,
        data      = X.fillna(0).iloc[record_idx].values,
        feature_names = X.columns.tolist(),
    )

    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(explanation, max_display=15, show=False)
    plt.title(f"SHAP Waterfall — {model_name} | Record #{record_idx}", fontsize=12)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Waterfall plot saved to %s", save_path)
    plt.close()

    # Generate text explanation for audit trail
    top_features = get_shap_feature_importance(
        shap_values[record_idx: record_idx + 1],
        X.columns.tolist(),
        top_n=5,
    )
    lines = [f"Record #{record_idx} flagged by {model_name}"]
    for _, row in top_features.iterrows():
        direction = "↑ raises" if shap_values[record_idx][
            X.columns.tolist().index(row["feature"])] > 0 else "↓ lowers"
        lines.append(f"  {row['feature']:<40} {direction} fraud score by {row['mean_abs_shap']:.4f}")
    return "\n".join(lines)




def plot_shap_bar(
    shap_values:   np.ndarray,
    feature_names: List[str],
    model_name:    str = "",
    top_n:         int = cfg.SHAP_MAX_DISPLAY,
    save_path:     Optional[Path] = None,
) -> None:
    """Bar chart of mean |SHAP| values — suitable for dissertation figures."""
    import shap

    imp = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).nlargest(top_n, "mean_abs_shap").sort_values("mean_abs_shap")

    fig, ax = plt.subplots(figsize=(8, top_n * 0.35 + 2))
    ax.barh(imp["feature"], imp["mean_abs_shap"], color="#e8614f", alpha=0.85)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
    ax.set_title(f"Feature Importance (SHAP) — {model_name}", fontsize=13)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("SHAP bar plot saved to %s", save_path)
    plt.close()




def explain_manufactured_normality(
    shap_values:       np.ndarray,
    feature_names:     List[str],
    coherence_features: List[str],
    smoothness_features: List[str],
) -> pd.DataFrame:
    importance = pd.DataFrame({
        "feature":       feature_names,
        "shap_mean_abs": np.abs(shap_values).mean(axis=0),
        "shap_mean_dir": shap_values.mean(axis=0),
    })

    def classify_feature(feat: str) -> str:
        if any(f.lower() in feat.lower() for f in coherence_features):
            return "Demographic Coherence"
        if any(f.lower() in feat.lower() for f in smoothness_features):
            return "Behavioural Smoothness"
        return "Standard Fraud Signals"

    importance["group"] = importance["feature"].apply(classify_feature)
    group_summary = importance.groupby("group").agg(
        total_shap    = ("shap_mean_abs", "sum"),
        mean_shap     = ("shap_mean_abs", "mean"),
        n_features    = ("feature", "count"),
        direction     = ("shap_mean_dir", "mean"),
    ).round(4)

    logger.info("Manufactured normality SHAP decomposition:\n%s", group_summary.to_string())
    return group_summary




def run_shap_pipeline(
    models:  Dict,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    save_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:

    if save_dir is None:
        save_dir = cfg.PLOTS_DIR / "shap"

    fraud_idx = y_test[y_test == 1].index[:5].tolist()   # First 5 fraud records
    all_importance = {}

    for name, (model, mtype) in models.items():
        logger.info("Running SHAP for %s...", name)
        try:
            shap_vals, explainer = compute_shap_values(model, X_test, model_type=mtype)

            # Global summary
            plot_shap_summary(shap_vals, X_test, model_name=name,
                              save_path=save_dir / f"{name}_summary.png")
            plot_shap_bar(shap_vals, X_test.columns.tolist(), model_name=name,
                          save_path=save_dir / f"{name}_bar.png")

            importance = get_shap_feature_importance(shap_vals, X_test.columns.tolist())
            all_importance[name] = importance

            # Local waterfall for flagged records
            for idx in fraud_idx[:3]:
                if idx < len(X_test):
                    plot_shap_waterfall(
                        explainer, shap_vals, X_test, record_idx=idx,
                        model_name=name,
                        save_path=save_dir / f"{name}_waterfall_{idx}.png",
                    )
        except Exception as exc:
            logger.error("SHAP failed for %s: %s", name, exc)

    return all_importance


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier

    X_d, y_d = make_classification(n_samples=1000, n_features=15, n_informative=8,
                                    weights=[0.95, 0.05], random_state=42)
    X_df  = pd.DataFrame(X_d, columns=[f"feat_{i}" for i in range(15)])
    y_ser = pd.Series(y_d, name="is_fraud")

    rf = RandomForestClassifier(n_estimators=50, random_state=42, class_weight="balanced")
    rf.fit(X_df, y_ser)

    shap_vals, expl = compute_shap_values(rf, X_df, model_type="tree")
    importance = get_shap_feature_importance(shap_vals, X_df.columns.tolist())
    print(importance.head(10))
    print("\nSHAP analysis module OK.")
