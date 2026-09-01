"""
evaluation/ablation.py — Ablation study runner for the JFPD.4 pipeline.

Systematically compares:
  1. Imbalance strategies: SMOTE vs GANified-SMOTE vs cost-sensitive vs Gaussian noise
  2. Feature group contribution: demographics vs +behavioural vs +device vs full
  3. Model tier comparison: Level 1 vs Level 2 vs Level 3 vs SIRS composite
  4. addr2 fairness ablation: with vs without addr2 (UK Equality Act 2010 proxy variable)

Per lit review §7 and methodology §2: ablation results are tested for statistical
significance using the Wilcoxon signed-rank test across cross-validation folds.

The addr2 ablation (§4) quantifies the accuracy cost of removing the addr2 feature,
which is flagged at Stage 4 as a nationality proxy under the UK Equality Act 2010.
This supports the dissertation's regulatory-compliance trade-off discussion (Chapters
4–7) without altering the primary pipeline, which retains addr2 throughout.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from evaluation.metrics import compare_models, evaluate_model, save_metrics, wilcoxon_significance

logger = logging.getLogger(__name__)


# ─── Imbalance Strategy Ablation ─────────────────────────────────────────────

def ablation_imbalance_strategies(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = cfg.CV_FOLDS,
    strategies: List[str] = ("smote", "smote_gan", "cost_sensitive", "gaussian_noise"),
    random_state: int = cfg.RANDOM_STATE,
) -> pd.DataFrame:
    """
    Cross-validate XGBoost under each imbalance strategy and compare AUC-PR, F1, MCC.

    Per Isangediok & Gajamannage (2022): the best strategy is dataset-dependent —
    this ablation determines the optimal approach for the specific fraud data used.
    """
    import xgboost as xgb
    from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef

    from src.imbalance.smote_strategy import apply_imbalance_strategy

    cv     = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    results = {s: {"aucpr": [], "f1": [], "mcc": []} for s in strategies}

    for strategy in strategies:
        logger.info("Ablation — imbalance strategy: %s", strategy)
        for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            try:
                out = apply_imbalance_strategy(X_tr, y_tr, strategy=strategy)
                if len(out) == 3:
                    X_res, y_res, cw = out
                else:
                    X_res, y_res = out
                    cw = 1.0

                model = xgb.XGBClassifier(
                    **cfg.XGB_BASE_PARAMS,
                    scale_pos_weight=cw,
                    n_estimators=300,
                    verbosity=0,
                )
                model.fit(X_res.fillna(-999), y_res)
                probs = model.predict_proba(X_val.fillna(-999))[:, 1]
                preds = (probs >= 0.5).astype(int)

                results[strategy]["aucpr"].append(average_precision_score(y_val, probs))
                results[strategy]["f1"].append(f1_score(y_val, preds, zero_division=0))
                results[strategy]["mcc"].append(matthews_corrcoef(y_val, preds))

            except Exception as exc:
                logger.error("Strategy %s, fold %d failed: %s", strategy, fold, exc)

    # Aggregate
    rows = []
    for s, metrics in results.items():
        rows.append({
            "strategy":    s,
            "aucpr_mean":  round(np.mean(metrics["aucpr"]), 4) if metrics["aucpr"] else None,
            "aucpr_std":   round(np.std(metrics["aucpr"]), 4) if metrics["aucpr"] else None,
            "f1_mean":     round(np.mean(metrics["f1"]), 4) if metrics["f1"] else None,
            "f1_std":      round(np.std(metrics["f1"]), 4) if metrics["f1"] else None,
            "mcc_mean":    round(np.mean(metrics["mcc"]), 4) if metrics["mcc"] else None,
        })

    df = pd.DataFrame(rows).sort_values("aucpr_mean", ascending=False)
    logger.info("Imbalance ablation results:\n%s", df.to_string())

    # Wilcoxon test: best vs second-best
    if len(strategies) >= 2 and len(results[strategies[0]]["aucpr"]) > 1:
        best    = df.iloc[0]["strategy"]
        second  = df.iloc[1]["strategy"]
        wilcoxon_significance(
            np.array(results[best]["aucpr"]),
            np.array(results[second]["aucpr"]),
            model_a=best, model_b=second,
        )

    return df


# ─── Feature Group Ablation ───────────────────────────────────────────────────

def ablation_feature_groups(
    df_full: pd.DataFrame,
    y: pd.Series,
    demographic_cols: List[str],
    behavioural_cols: List[str],
    device_cols:      List[str],
    cv_folds: int = cfg.CV_FOLDS,
    random_state: int = cfg.RANDOM_STATE,
) -> pd.DataFrame:
    """
    Compare model performance under four feature configurations:
      1. Demographics only
      2. Demographics + Behavioural
      3. Demographics + Behavioural + Device
      4. All features (full set)

    This directly addresses secondary objective 3:
    'Engineer features that capture identity inconsistency and behavioural irregularity.'
    """
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    feature_configs = {
        "demographic_only":   demographic_cols,
        "demo_+_behavioural": demographic_cols + behavioural_cols,
        "demo_+_behav_+_dev": demographic_cols + behavioural_cols + device_cols,
        "all_features":       demographic_cols + behavioural_cols + device_cols,
    }

    cv   = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    rows = []

    for config_name, cols in feature_configs.items():
        present_cols = [c for c in cols if c in df_full.columns]
        if not present_cols:
            logger.warning("Config '%s' has no valid columns, skipping.", config_name)
            continue

        X_cfg = df_full[present_cols]
        aucpr_scores = []

        for _, (tr_idx, val_idx) in enumerate(cv.split(X_cfg, y)):
            X_tr, X_val = X_cfg.iloc[tr_idx], X_cfg.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

            cw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
            model = xgb.XGBClassifier(
                **cfg.XGB_BASE_PARAMS,
                scale_pos_weight=cw,
                n_estimators=200,
                verbosity=0,
            )
            model.fit(X_tr.fillna(-999), y_tr)
            probs = model.predict_proba(X_val.fillna(-999))[:, 1]
            aucpr_scores.append(average_precision_score(y_val, probs))

        rows.append({
            "feature_config":  config_name,
            "n_features":      len(present_cols),
            "aucpr_mean":      round(np.mean(aucpr_scores), 4),
            "aucpr_std":       round(np.std(aucpr_scores), 4),
        })
        logger.info("Feature ablation '%s': AUC-PR=%.4f ± %.4f",
                    config_name, rows[-1]["aucpr_mean"], rows[-1]["aucpr_std"])

    return pd.DataFrame(rows).sort_values("aucpr_mean", ascending=False)


# ─── addr2 Fairness Ablation ──────────────────────────────────────────────────

def ablation_addr2_removal(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val:   pd.DataFrame,
    y_val:   pd.Series,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    feature_cols: List[str],
    df_full_enc: Optional[pd.DataFrame] = None,
    anomaly_models: Optional[Dict] = None,
    class_weight: float = 1.0,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Fairness ablation: quantify the accuracy cost of removing addr2 from the feature
    matrix, to support the dissertation's regulatory-compliance trade-off discussion.

    addr2 encodes the purchaser's country code in the IEEE-CIS dataset and is flagged
    by Stage 4's proxy-compliance check as a potential nationality proxy under the
    UK Equality Act 2010.  This ablation trains the primary Level 2 models (XGBoost
    and LightGBM) both with and without addr2, evaluates both on the same held-out
    test set, and optionally re-runs the SIRS composite to show how the exclusion
    propagates to the ensemble-level score.

    NOTE: addr2 is NOT removed from the main pipeline.  This is a secondary, clearly
    labelled comparison only — the baseline (with addr2) remains the primary reported
    result in Chapters 4–7.

    Args:
        X_train:       Post-resampling training features (full column set)
        y_train:       Training labels (post-resampling)
        X_val:         Validation features (full column set)
        y_val:         Validation labels
        X_test:        Held-out test features (full column set)
        y_test:        Held-out test labels
        feature_cols:  Full ordered feature column list (from Stage 4)
        df_full_enc:   Full encoded dataset — used as reference for SIRS normalisation
        anomaly_models: Dict with keys 'IsoForest' and 'Autoencoder' for SIRS re-run
        class_weight:  scale_pos_weight passed to both model architectures
        save_path:     If provided, save the comparison table as CSV

    Returns:
        pd.DataFrame with columns:
            model | condition | aucpr | f1 | recall | mcc | precision | roc_auc
            | n_features
        Rows cover {XGBoost, LightGBM} × {with_addr2, without_addr2} plus up to two
        SIRS rows if anomaly_models is provided.
    """
    import xgboost as xgb
    import lightgbm as lgb
    from sklearn.metrics import average_precision_score
    from evaluation.metrics import evaluate_model

    # ── 1. Detect addr2 columns ───────────────────────────────────────────────
    addr2_cols = [c for c in X_train.columns if "addr2" in c.lower()]
    n_addr2    = len(addr2_cols)

    if n_addr2 == 0:
        logger.warning(
            "addr2 ablation: no 'addr2' columns found in feature matrix — "
            "addr2 may already be absent or was renamed.  Returning empty table."
        )
        return pd.DataFrame()

    logger.info(
        "addr2 ablation: detected %d addr2-related column(s): %s",
        n_addr2, addr2_cols,
    )
    logger.info(
        "addr2 ablation — feature counts: with=%d  |  without=%d",
        X_train.shape[1], X_train.shape[1] - n_addr2,
    )

    # ── 2. Build addr2-removed datasets ──────────────────────────────────────
    X_train_no = X_train.drop(columns=addr2_cols)
    X_val_no   = X_val.drop(columns=addr2_cols)
    X_test_no  = X_test.drop(columns=addr2_cols)

    # Sanity-check: confirm column count reduced by exactly n_addr2
    expected_cols = X_test.shape[1] - n_addr2
    actual_cols   = X_test_no.shape[1]
    if actual_cols != expected_cols:
        logger.error(
            "addr2 ablation column-count mismatch: expected %d, got %d",
            expected_cols, actual_cols,
        )
    else:
        logger.info(
            "addr2 ablation — column count sanity check PASSED: "
            "%d (with) → %d (without), delta=%d",
            X_test.shape[1], actual_cols, n_addr2,
        )

    # ── 3. Helper: train both models under one feature set ────────────────────
    def _train_and_eval(
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_te: pd.DataFrame,
        y_te: pd.Series,
        X_vl: pd.DataFrame,
        y_vl: pd.Series,
        label: str,
    ) -> List[Dict]:
        """Train XGBoost and LightGBM; return evaluate_model results for both."""
        rows_inner = []

        # XGBoost
        try:
            xgb_params = {**cfg.XGB_BASE_PARAMS, "scale_pos_weight": class_weight}
            xgb_model = xgb.XGBClassifier(
                **xgb_params,
                n_estimators=1000,
                early_stopping_rounds=30,
                verbosity=0,
            )
            xgb_model.fit(
                X_tr.fillna(-999).values.astype(np.float32),
                y_tr.values.astype(np.float32),
                eval_set=[(X_vl.fillna(-999).values.astype(np.float32), y_vl.values)],
                verbose=False,
            )
            xgb_probs = xgb_model.predict_proba(
                X_te.fillna(-999).values.astype(np.float32)
            )[:, 1]
            xgb_preds = (xgb_probs >= 0.5).astype(int)
            xgb_met   = evaluate_model(
                y_te.values, xgb_preds, xgb_probs,
                model_name=f"XGBoost ({label})", verbose=False,
            )
            xgb_met["condition"]  = label
            xgb_met["n_features"] = X_tr.shape[1]
            rows_inner.append(xgb_met)
            logger.info(
                "addr2 ablation — XGBoost %s: AUC-PR=%.4f | F1=%.4f | "
                "Recall=%.4f | MCC=%.4f | n_features=%d",
                label, xgb_met["aucpr"], xgb_met["f1"],
                xgb_met["recall"], xgb_met["mcc"], X_tr.shape[1],
            )
        except Exception as exc:
            logger.error("addr2 ablation — XGBoost %s failed: %s", label, exc)
            xgb_model = None  # Used later for SIRS; will be skipped if None

        # LightGBM
        lgb_model = None
        try:
            lgb_params = {**cfg.LGB_BASE_PARAMS, "scale_pos_weight": class_weight}
            lgb_model = lgb.LGBMClassifier(**lgb_params, n_estimators=1000)
            lgb_model.fit(
                X_tr.fillna(-999), y_tr,
                eval_set=[(X_vl.fillna(-999), y_vl)],
                callbacks=[
                    lgb.early_stopping(30, verbose=False),
                    lgb.log_evaluation(period=-1),
                ],
            )
            lgb_probs = lgb_model.predict_proba(X_te.fillna(-999))[:, 1]
            lgb_preds = (lgb_probs >= 0.5).astype(int)
            lgb_met   = evaluate_model(
                y_te.values, lgb_preds, lgb_probs,
                model_name=f"LightGBM ({label})", verbose=False,
            )
            lgb_met["condition"]  = label
            lgb_met["n_features"] = X_tr.shape[1]
            rows_inner.append(lgb_met)
            logger.info(
                "addr2 ablation — LightGBM %s: AUC-PR=%.4f | F1=%.4f | "
                "Recall=%.4f | MCC=%.4f | n_features=%d",
                label, lgb_met["aucpr"], lgb_met["f1"],
                lgb_met["recall"], lgb_met["mcc"], X_tr.shape[1],
            )
        except Exception as exc:
            logger.error("addr2 ablation — LightGBM %s failed: %s", label, exc)

        return rows_inner, xgb_model, lgb_model

    # ── 4. Train both conditions ──────────────────────────────────────────────
    logger.info("addr2 ablation — training baseline (with addr2)...")
    rows_with, xgb_with, lgb_with = _train_and_eval(
        X_train, y_train, X_test, y_test, X_val, y_val, label="with_addr2"
    )

    logger.info("addr2 ablation — training reduced (without addr2)...")
    rows_without, xgb_without, lgb_without = _train_and_eval(
        X_train_no, y_train, X_test_no, y_test, X_val_no, y_val, label="without_addr2"
    )

    all_rows = rows_with + rows_without

    # ── 5. SIRS re-run (optional) ─────────────────────────────────────────────
    if anomaly_models is not None and df_full_enc is not None:
        try:
            from src.models.sirs           import SIRSScorer
            from src.models.level2_anomaly import compute_anomaly_score

            def _minmax_norm(
                series_test: pd.Series,
                col: str,
                df_ref: pd.DataFrame,
            ) -> np.ndarray:
                """Min-max scale to [0,1] using reference dataset range."""
                raw = series_test.values.astype(np.float32)
                if col in df_ref.columns:
                    ref_min = float(df_ref[col].min())
                    ref_max = float(df_ref[col].max())
                else:
                    ref_min, ref_max = float(raw.min()), float(raw.max())
                span = ref_max - ref_min
                return np.zeros_like(raw) if span == 0 else np.clip(
                    (raw - ref_min) / span, 0.0, 1.0
                )

            anomaly_scores = compute_anomaly_score(
                anomaly_models["IsoForest"],
                anomaly_models["Autoencoder"],
                X_test,
            )
            coherence_score  = _minmax_norm(
                X_test.get("shared_device_score", pd.Series(0.0, index=X_test.index)),
                "shared_device_score", df_full_enc,
            )
            smoothness_score = _minmax_norm(
                X_test.get("smoothness_score", pd.Series(0.0, index=X_test.index)),
                "smoothness_score", df_full_enc,
            )

            for sirs_label, xgb_m, lgb_m, X_te in [
                ("with_addr2",    xgb_with,    lgb_with,    X_test),
                ("without_addr2", xgb_without, lgb_without, X_test_no),
            ]:
                if xgb_m is None or lgb_m is None:
                    logger.warning(
                        "addr2 ablation — skipping SIRS %s: model unavailable",
                        sirs_label,
                    )
                    continue

                xgb_p = xgb_m.predict_proba(
                    X_te.fillna(-999).values.astype(np.float32)
                )[:, 1]
                lgb_p = lgb_m.predict_proba(X_te.fillna(-999))[:, 1]
                ensemble_p = np.maximum(xgb_p, lgb_p)

                # Re-calibrate SIRS weights for this specific condition.
                # Calibration uses y_val projected through the condition's models
                # (avoids test-set leakage into weight selection).
                xgb_val_p = xgb_m.predict_proba(
                    X_val.fillna(-999).values.astype(np.float32)
                    if sirs_label == "with_addr2"
                    else X_val_no.fillna(-999).values.astype(np.float32)
                )[:, 1]
                lgb_val_p = lgb_m.predict_proba(
                    X_val.fillna(-999)
                    if sirs_label == "with_addr2"
                    else X_val_no.fillna(-999)
                )[:, 1]
                ensemble_val_p = np.maximum(xgb_val_p, lgb_val_p)
                anomaly_val = compute_anomaly_score(
                    anomaly_models["IsoForest"],
                    anomaly_models["Autoencoder"],
                    X_val,
                )
                coherence_val  = _minmax_norm(
                    X_val.get("shared_device_score", pd.Series(0.0, index=X_val.index)),
                    "shared_device_score", df_full_enc,
                )
                smoothness_val = _minmax_norm(
                    X_val.get("smoothness_score", pd.Series(0.0, index=X_val.index)),
                    "smoothness_score", df_full_enc,
                )

                scorer = SIRSScorer()
                scorer.calibrate(
                    ensemble_scores   = ensemble_val_p,
                    anomaly_scores    = anomaly_val,
                    coherence_scores  = coherence_val,
                    smoothness_scores = smoothness_val,
                    y_true            = y_val.values,
                    n_trials          = 30,  # Fewer trials — ablation, not primary run
                )

                sirs_df = scorer.score(
                    ensemble_scores   = ensemble_p,
                    anomaly_scores    = anomaly_scores,
                    coherence_scores  = coherence_score,
                    smoothness_scores = smoothness_score,
                )
                sirs_scores = sirs_df["sirs"].values
                sirs_preds  = (sirs_scores >= cfg.SIRS_THRESHOLDS["MEDIUM"]).astype(int)
                sirs_met    = evaluate_model(
                    y_test.values, sirs_preds, sirs_scores,
                    model_name=f"SIRS ({sirs_label})", verbose=False,
                )
                sirs_met["condition"]  = sirs_label
                sirs_met["n_features"] = X_te.shape[1]
                all_rows.append(sirs_met)
                logger.info(
                    "addr2 ablation — SIRS %s: AUC-PR=%.4f | weights=%s",
                    sirs_label, sirs_met["aucpr"], scorer.weights,
                )

        except Exception as exc:
            logger.error(
                "addr2 ablation — SIRS re-run failed (non-fatal): %s", exc,
                exc_info=True,
            )

    # ── 6. Assemble comparison table ──────────────────────────────────────────
    if not all_rows:
        logger.warning("addr2 ablation produced no results — returning empty table.")
        return pd.DataFrame()

    display_cols = [
        "model_name", "condition", "aucpr", "f1", "recall",
        "mcc", "precision", "roc_auc", "n_features",
    ]
    df_result = pd.DataFrame(all_rows)
    df_result  = df_result[[c for c in display_cols if c in df_result.columns]].copy()

    # Compute per-model percentage-point drop in AUC-PR
    _base_aucpr: Dict[str, float] = {}
    for row in df_result.itertuples():
        base_name = getattr(row, "model_name", "").split(" (")[0]  # e.g. "XGBoost"
        if getattr(row, "condition", "") == "with_addr2":
            _base_aucpr[base_name] = row.aucpr

    def _pp_drop(r) -> Optional[float]:
        base = r["model_name"].split(" (")[0]
        if r["condition"] == "without_addr2" and base in _base_aucpr:
            return round((_base_aucpr[base] - r["aucpr"]) * 100, 2)
        return None

    df_result["aucpr_drop_pp"] = df_result.apply(_pp_drop, axis=1)

    logger.info(
        "addr2 fairness ablation results:\n%s",
        df_result.to_string(index=False),
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df_result.to_csv(save_path, index=False)
        logger.info("addr2 ablation results saved to %s", save_path)

    return df_result


# ─── Model Tier Comparison ────────────────────────────────────────────────────

def compare_model_tiers(
    tier_results: Dict[str, Dict],
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Assemble the main model comparison table from results collected
    across Level 1, Level 2, Level 3, and SIRS.

    Expected input format:
        {
          "Level 1 - LR":      evaluate_model() result dict,
          "Level 1 - RF":      ...,
          "Level 2 - XGBoost": ...,
          ...
          "SIRS Composite":    ...,
        }
    """
    results_list = [{"model_name": name, **metrics}
                    for name, metrics in tier_results.items()]
    df = compare_models(results_list, sort_by="aucpr")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
        logger.info("Model tier comparison saved to %s", save_path)

    logger.info("Model tier comparison:\n%s", df.to_string())
    return df


# ─── Generate Ablation Report ─────────────────────────────────────────────────

def generate_ablation_report(
    imbalance_df:  pd.DataFrame,
    feature_df:    pd.DataFrame,
    tier_df:       pd.DataFrame,
    addr2_df:      Optional[pd.DataFrame] = None,
    save_path:     Optional[Path] = None,
) -> str:
    """
    Assemble all ablation results into a single formatted text/markdown report
    suitable for inclusion in the dissertation's methodology chapter.

    Args:
        imbalance_df: Output of ablation_imbalance_strategies()
        feature_df:   Output of ablation_feature_groups()
        tier_df:      Output of compare_model_tiers()
        addr2_df:     Output of ablation_addr2_removal() — optional fairness ablation
        save_path:    If provided, write report to this path
    """
    lines = [
        "# JFPD.4 — Ablation Study Report",
        "",
        "## 1. Imbalance Strategy Comparison (XGBoost, 5-fold CV)",
        imbalance_df.to_markdown(index=False) if not imbalance_df.empty else "No results.",
        "",
        "## 2. Feature Group Ablation",
        feature_df.to_markdown(index=False) if not feature_df.empty else "No results.",
        "",
        "## 3. Model Tier Comparison",
        tier_df.to_markdown(index=False) if not tier_df.empty else "No results.",
        "",
    ]

    if addr2_df is not None and not addr2_df.empty:
        lines += [
            "## 4. addr2 Fairness Ablation (UK Equality Act 2010 Compliance)",
            "",
            "> addr2 encodes the purchaser's country code and is flagged as a potential "
            "nationality proxy under the UK Equality Act 2010.  The table below shows "
            "AUC-PR with and without addr2 in the feature matrix.  `aucpr_drop_pp` is the "
            "percentage-point reduction caused by removing addr2.",
            "",
            addr2_df.to_markdown(index=False),
            "",
        ]

    lines += [
        "> **Note**: Accuracy is excluded from all tables per the methodology.",
        "> AUC-PR is the primary metric under class imbalance.",
    ]

    report = "\n".join(lines)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(report, encoding="utf-8")
        logger.info("Ablation report saved to %s", save_path)

    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from sklearn.datasets import make_classification

    X_d, y_d = make_classification(
        n_samples=3000, n_features=20, n_informative=10,
        weights=[0.95, 0.05], random_state=42,
    )
    X_df  = pd.DataFrame(X_d, columns=[f"f{i}" for i in range(20)])
    y_ser = pd.Series(y_d, name="is_fraud")

    imb_df = ablation_imbalance_strategies(X_df, y_ser, cv_folds=3,
                                            strategies=["smote", "cost_sensitive"])
    print("\nImbalance ablation:\n", imb_df)
    print("\nAblation module OK.")
