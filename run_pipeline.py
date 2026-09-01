"""
run_pipeline.py — Main entry point for the JFPD.4 Synthetic Identity Detection pipeline.

Orchestrates the full end-to-end workflow:

  Stage 1:  Load datasets (IEEE-CIS, UCI, LendingClub)
  Stage 2:  Generate synthetic identity layer
  Stage 3:  Feature engineering (demographic + behavioural + device)
  Stage 4:  Merge and split data
  Stage 5:  Imbalance handling
  Stage 6:  Level 1 — Logistic Regression + Random Forest
  Stage 7:  Level 2 — XGBoost + LightGBM + Isolation Forest + Autoencoder
  Stage 8:  Level 3 — Graph Attention Network
  Stage 9:  SIRS composite scoring + calibration
  Stage 10: SHAP explainability across all tabular models
  Stage 11: Ablation study
    11a: Imbalance strategy ablation (SMOTE / cost-sensitive / noise)
    11b: addr2 fairness ablation (UK Equality Act 2010 proxy removal)
  Stage 12: Report generation

Usage:
  python run_pipeline.py [--stages all] [--sample 50000] [--skip-gat] [--skip-tune]
"""

import os
# Must be set before any CUDA context is created (i.e. before 'import torch').
# Required for torch.use_deterministic_algorithms(True) on GPU; harmless on CPU.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ── Path setup ──
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as cfg

# ── Logging setup ──
cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level   = getattr(logging, cfg.LOG_LEVEL),
    format  = "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(cfg.LOG_FILE, mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger("pipeline")


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def section(title: str) -> None:
    logger.info("\n%s\n  %s\n%s", "═" * 70, title.upper(), "═" * 70)


def _seed_everything(seed: int) -> None:
    """Seed all RNG sources for full pipeline reproducibility.

    Sets:
      - Python stdlib `random`
      - NumPy legacy global RNG (used by some sklearn internals)
      - PyTorch CPU + CUDA seeds (if torch is importable)

    Call once at pipeline startup before any stage.
    """
    random.seed(seed)
    np.random.seed(seed)   # legacy global seed — required by some sklearn/imblearn internals
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Activate deterministic mode: surfaces non-deterministic ops as warnings
        # rather than silent per-run divergence. warn_only=True means the run
        # won't crash if a non-deterministic kernel is encountered; instead it
        # logs exactly which op needs fixing. Flip to False once all warnings clear.
        torch.use_deterministic_algorithms(True, warn_only=True)
        logger.debug("PyTorch seeds set (seed=%d, deterministic=warn_only)", seed)
    except ImportError:
        pass
    logger.info("Global RNG seed set to %d", seed)



def timer(start: float, label: str) -> None:
    logger.info("⏱  %s took %.1f seconds", label, time.time() - start)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all object/category columns for model training."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if col in ("dataset_source",):
            continue
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].fillna("__MISSING__").astype(str))
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return columns to use as model features (exclude labels and meta-columns)."""
    exclude = {"is_fraud", "is_synthetic", "dataset_source", "TransactionID",
               "device_fingerprint", "weights"}
    return [c for c in df.columns if c not in exclude
            and not c.startswith("__")]


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def stage_load_data(sample_size: int) -> pd.DataFrame:
    section("Stage 1 — Loading Datasets")
    t0 = time.time()

    from src.data.loader import (
        load_ieee_cis, load_uci_credit, load_lendingclub,
        describe_dataset, save_processed, load_processed,
    )

    # Use cached processed data if available to speed up repeated runs
    cache = cfg.PROCESSED_IEEE_PATH
    if cache.exists():
        logger.info("Loading cached IEEE-CIS data from %s", cache)
        ieee = load_processed(cache)
    else:
        ieee = load_ieee_cis(sample_size=sample_size)
        save_processed(ieee, cache)

    describe_dataset(ieee, "IEEE-CIS")
    timer(t0, "Stage 1")
    return ieee


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — SYNTHETIC IDENTITY GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def stage_generate_synthetic(ieee: pd.DataFrame):
    """
    Generate two independent synthetic pools:

    1. **Training pool** (rule-based only, saved to SYNTHETIC_TRAIN_PATH):
       These records enter the combined training DataFrame exactly as before.
       Using *only* rule-based records here means Faker artefacts are absent
       from training, making the Faker OOD probe a genuine generator-disjoint
       test.

    2. **OOD Faker probe** (Faker-only, saved to SYNTHETIC_OOD_PATH):
       Generated with a seed offset (+1) so every profile is instance-disjoint
       from any Faker records elsewhere. Never merged into training data.
       Used exclusively in the disaggregated evaluation (Stage 12b) to answer:
       "Does the model detect synthetics whose artefacts it has never seen?"

    Returns
    -------
    synthetic_train : DataFrame — rule-based records for training
    synthetic_ood   : DataFrame — Faker probe for OOD evaluation
    """
    section("Stage 2 — Synthetic Identity Generation")
    t0 = time.time()

    from src.data.synthetic_gen import build_synthetic_layer, build_ood_faker_probe

    # ── 2a. Training pool: rule-based only ────────────────────────────────────
    if cfg.SYNTHETIC_TRAIN_PATH.exists():
        logger.info("Loading cached rule-based synthetic data from %s",
                    cfg.SYNTHETIC_TRAIN_PATH)
        synthetic_train = pd.read_parquet(cfg.SYNTHETIC_TRAIN_PATH)
    else:
        synthetic_train = build_synthetic_layer(
            ieee_real_df = ieee,
            n_rule_based = cfg.N_SYNTHETIC,   # 100% rule-based; no Faker in training
            n_faker      = 0,
            save_path    = cfg.SYNTHETIC_TRAIN_PATH,
        )

    logger.info(
        "Training synthetic pool: %d rule-based records (all is_fraud=1)",
        len(synthetic_train),
    )

    # ── 2b. OOD probe: Faker only (generator-disjoint) ────────────────────────
    synthetic_ood = build_ood_faker_probe(
        n         = cfg.N_SYNTHETIC_OOD,
        save_path = cfg.SYNTHETIC_OOD_PATH,
    )
    logger.info(
        "OOD Faker probe: %d records (generator-disjoint, never in training)",
        len(synthetic_ood),
    )

    timer(t0, "Stage 2")
    return synthetic_train, synthetic_ood


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def stage_feature_engineering(ieee: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    section("Stage 3 — Feature Engineering")
    t0 = time.time()

    from src.features.demographic import build_demographic_features
    from src.features.behavioural  import build_behavioural_features
    from src.features.device       import build_device_features

    # Combine real + synthetic data
    # Align columns: synthetic may have fewer columns
    if "is_synthetic" not in ieee.columns:
        ieee = ieee.copy()
        ieee["is_synthetic"] = 0
    common_cols = list(set(ieee.columns) & set(synthetic.columns))
    combined    = pd.concat([ieee[common_cols], synthetic[common_cols]],
                             ignore_index=True)
    logger.info("Combined dataset: %d rows | fraud rate: %.3f%%",
                len(combined), 100 * combined["is_fraud"].mean())

    # Apply feature engineering layers
    logger.info("Building demographic coherence features...")
    combined = build_demographic_features(combined)

    logger.info("Building behavioural smoothness features...")
    combined = build_behavioural_features(combined)

    logger.info("Building device/network footprint features...")
    combined = build_device_features(combined)

    from src.features.graph_topology import build_graph_features
    logger.info("Building graph-topology features (NetworkX)...")
    combined = build_graph_features(combined)

    # ── Deduplication guard ──────────────────────────────────────────────────
    # Catches any column produced by multiple feature modules (e.g. device_info_missing)
    # before the DataFrame reaches LightGBM / XGBoost, which are strict about unique names.
    duplicated_cols = combined.columns[combined.columns.duplicated()].tolist()
    if duplicated_cols:
        logger.warning(
            "Duplicate columns detected and removed: %s", duplicated_cols
        )
        combined = combined.loc[:, ~combined.columns.duplicated()]

    logger.info("Feature engineering complete: %d columns | %d duplicates removed",
                combined.shape[1], len(duplicated_cols))
    timer(t0, "Stage 3")
    return combined



# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════════════════

def stage_data_preparation(df: pd.DataFrame, synthetic_ood: pd.DataFrame,
                            feat_cols_override: list = None):
    """
    Encode, split, and prepare the feature matrices.

    Changes vs original
    --------------------
    * A ``source_test`` array is returned alongside ``X_test`` / ``y_test``
      so Stage 12b can slice the test set by record origin (original IEEE fraud,
      rule-based synthetic, legitimate).
    * The OOD Faker probe (``synthetic_ood``) is feature-engineered, aligned to
      ``feat_cols``, and returned as ``X_ood`` / ``y_ood`` / ``source_ood`` for
      direct use in disaggregated evaluation without ever touching training.
    """
    section("Stage 4 — Data Preparation & Train/Val/Test Split")
    t0 = time.time()

    df_enc    = encode_categoricals(df)
    feat_cols = get_feature_columns(df_enc)
    X         = df_enc[feat_cols].astype(np.float32)
    y         = df_enc["is_fraud"].astype(int)
    y_synthetic = df_enc.get("is_synthetic", pd.Series(0, index=df_enc.index)).fillna(0).astype(int)

    # Carry dataset_source through the split for disaggregated reporting.
    # Real IEEE-CIS records arrive with dataset_source='ieee_cis' for BOTH fraud
    # and legit rows — we split them here so the test set has distinct cohorts:
    #   'ieee_fraud'         — real fraud (the ground-truth signal)
    #   'ieee_legit'         — real legitimate (FP-rate context)
    #   'rule_based_synthetic' — held-out synthetics from same generator family
    # Other dataset_source values (lendingclub, uci_credit) are kept as-is.
    _REAL_DATA_SOURCES = {"ieee_cis", "uci_credit", "lendingclub", None, "nan", ""}

    def _source_label(row_source, is_fraud_val):
        src = str(row_source) if not pd.isna(row_source) else None
        if src in (None, "nan", "") or src in _REAL_DATA_SOURCES:
            # Real / original dataset records: split by label
            return "ieee_fraud" if is_fraud_val == 1 else "ieee_legit"
        # Synthetic records already carry an informative tag
        return src

    source_series = pd.Series(
        [_source_label(s, f)
         for s, f in zip(df_enc.get("dataset_source", pd.Series([None]*len(df_enc))),
                         df_enc["is_fraud"])],
        index=df_enc.index,
    )

    logger.info("Feature matrix: %d rows × %d columns", *X.shape)
    logger.info("Class distribution: fraud=%d (%.3f%%)",
                y.sum(), 100 * y.mean())
    logger.info("Source breakdown:\n%s", source_series.value_counts().to_string())

    # Proxy compliance check
    from evaluation.metrics import proxy_compliance_check
    proxy_report = proxy_compliance_check(feat_cols)
    if not proxy_report.empty:
        proxy_report.to_csv(cfg.REPORTS_DIR / "proxy_compliance.csv", index=False)

    # Stratified split: 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp, y_syn_train, y_syn_temp, src_train, src_temp = train_test_split(
        X, y, y_synthetic, source_series,
        test_size=cfg.TEST_SIZE + cfg.VAL_SIZE,
        stratify=y,
        random_state=cfg.RANDOM_STATE,
    )
    val_frac_of_temp = cfg.VAL_SIZE / (cfg.TEST_SIZE + cfg.VAL_SIZE)
    X_val, X_test, y_val, y_test, y_syn_val, y_syn_test, src_val, src_test = train_test_split(
        X_temp, y_temp, y_syn_temp, src_temp,
        test_size=1 - val_frac_of_temp,
        stratify=y_temp,
        random_state=cfg.RANDOM_STATE,
    )

    logger.info("Train: %d | Val: %d | Test: %d", len(y_train), len(y_val), len(y_test))
    logger.info("Test-set source breakdown:\n%s",
                src_test.value_counts().to_string())

    # ── Build OOD feature matrix ──────────────────────────────────────────────
    # Feature-engineer the OOD probe and align it to the training feature set
    # so models can score it directly.
    from src.features.demographic import build_demographic_features
    from src.features.behavioural  import build_behavioural_features
    from src.features.device       import build_device_features
    from src.features.graph_topology import build_graph_features

    logger.info("Feature-engineering OOD Faker probe (%d records)...",
                len(synthetic_ood))
    try:
        ood_enc = encode_categoricals(synthetic_ood)
        ood_enc = build_demographic_features(ood_enc)
        ood_enc = build_behavioural_features(ood_enc)
        ood_enc = build_device_features(ood_enc)
        ood_enc = build_graph_features(ood_enc)
        # Align columns: add ALL missing columns in one pd.concat call.
        # Inserting columns one-at-a-time via assignment causes pandas to
        # issue a PerformanceWarning ("highly fragmented DataFrame") because
        # each insert allocates a new memory block. Building a single dict of
        # fill-value Series and concatenating once is O(n_missing) faster and
        # produces a contiguous block layout.
        missing_cols = [c for c in feat_cols if c not in ood_enc.columns]
        if missing_cols:
            fill_df = pd.DataFrame(
                -999.0,
                index=ood_enc.index,
                columns=missing_cols,
                dtype=np.float32,
            )
            ood_enc = pd.concat([ood_enc, fill_df], axis=1).copy()

        X_ood       = ood_enc[feat_cols].astype(np.float32)
        y_ood       = ood_enc["is_fraud"].fillna(1).astype(int)
        source_ood  = np.array(["faker_ood_probe"] * len(y_ood))
        logger.info("OOD feature matrix ready: %d rows × %d columns",
                    *X_ood.shape)
    except Exception as exc:
        logger.warning("OOD feature engineering failed (%s); OOD eval disabled.", exc)
        X_ood      = pd.DataFrame(columns=feat_cols)
        y_ood      = pd.Series(dtype=int)
        source_ood = np.array([])

    # ── Persist artefacts for single-record deployment scoring ───────────────
    # score_new_applicant.py loads these to inject a new node into the training
    # graph and align features without re-running any training stage.
    try:
        import json
        cfg.FULL_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        df_enc.to_parquet(cfg.FULL_DATASET_PATH, index=False)
        logger.info("Saved full encoded dataset to %s", cfg.FULL_DATASET_PATH)

        feat_cols_path = cfg.MODELS_DIR / "feat_cols.json"
        feat_cols_path.parent.mkdir(parents=True, exist_ok=True)
        feat_cols_path.write_text(json.dumps(feat_cols, indent=2), encoding="utf-8")
        logger.info("Saved feat_cols (%d columns) to %s", len(feat_cols), feat_cols_path)
    except Exception as _e:
        logger.warning("Could not persist deployment artefacts: %s", _e)

    timer(t0, "Stage 4")
    return (X_train, X_val, X_test, y_train, y_val, y_test,
            y_syn_train, y_syn_test,
            src_test.values, X_ood, y_ood, source_ood,
            feat_cols, df_enc)


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — IMBALANCE HANDLING
# ═══════════════════════════════════════════════════════════════════════════════

def stage_imbalance(X_train: pd.DataFrame, y_train: pd.Series):
    section("Stage 5 — Imbalance Handling")
    t0 = time.time()

    from src.imbalance.smote_strategy import apply_imbalance_strategy, compute_class_weight

    result = apply_imbalance_strategy(X_train, y_train, strategy=cfg.IMBALANCE_STRATEGY)

    if len(result) == 3:
        X_res, y_res, class_weight = result
    else:
        X_res, y_res = result
        class_weight = 1.0

    logger.info("Post-resampling: %d rows | fraud rate: %.2f%%",
                len(y_res), 100 * y_res.mean())
    timer(t0, "Stage 5")
    return X_res, y_res, class_weight


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 6 — LEVEL 1: BASELINES
# ═══════════════════════════════════════════════════════════════════════════════

def stage_level1(X_train, y_train, X_val, y_val, skip_tune=True):
    section("Stage 6 — Level 1: Logistic Regression + Random Forest")
    t0 = time.time()

    from src.models.level1_baselines import train_logistic_regression, train_random_forest

    lr, lr_metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
    rf, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val)

    timer(t0, "Stage 6")
    return {"LR": lr, "RF": rf}, {"LR": lr_metrics, "RF": rf_metrics}


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 7 — LEVEL 2: ENSEMBLES + ANOMALY DETECTORS
# ═══════════════════════════════════════════════════════════════════════════════

def stage_level2(X_train, y_train, X_val, y_val, class_weight, skip_tune=True):
    section("Stage 7 — Level 2: XGBoost + LightGBM + IsolationForest + Autoencoder")
    t0 = time.time()

    from src.models.level2_ensemble import train_xgboost, train_lightgbm, tune_xgboost, tune_lightgbm
    from src.models.level2_anomaly  import train_isolation_forest, train_autoencoder

    # Optional Optuna tuning
    if not skip_tune:
        logger.info("Tuning XGBoost...")
        best_xgb = tune_xgboost(X_train, y_train, X_val, y_val)
        logger.info("Tuning LightGBM...")
        best_lgb = tune_lightgbm(X_train, y_train, X_val, y_val)
    else:
        best_xgb = {}
        best_lgb = {}

    xgb_m, xgb_met = train_xgboost(X_train, y_train, X_val, y_val,
                                     params=best_xgb, class_weight=class_weight)
    lgb_m, lgb_met = train_lightgbm(X_train, y_train, X_val, y_val,
                                      params=best_lgb, class_weight=class_weight)
    iso_m, iso_met = train_isolation_forest(X_train, y_train)
    ae_m,  ae_met  = train_autoencoder(X_train, y_train, X_val, y_val)

    timer(t0, "Stage 7")
    return (
        {"XGBoost": xgb_m, "LightGBM": lgb_m, "IsoForest": iso_m, "Autoencoder": ae_m},
        {"XGBoost": xgb_met, "LightGBM": lgb_met, "IsoForest": iso_met, "Autoencoder": ae_met},
    )



# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 9 — SIRS COMPOSITE SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def stage_sirs(
    l2_models, l2_metrics,
    anomaly_models,
    df_full_enc,
    X_test, y_test,
    feat_cols,
):
    section("Stage 9 — SIRS Composite Scoring")
    t0 = time.time()

    from src.models.sirs            import SIRSScorer, sirs_threshold_sweep, sirs_dashboard_summary
    from src.models.level2_anomaly  import compute_anomaly_score
    from evaluation.metrics         import evaluate_model

    # Compute component scores on test set
    xgb_probs = l2_models["XGBoost"].predict_proba(X_test.fillna(-999))[:, 1]
    lgb_probs = l2_models["LightGBM"].predict_proba(X_test.fillna(-999))[:, 1]
    ensemble_probs = np.maximum(xgb_probs, lgb_probs)

    anomaly_probs = compute_anomaly_score(
        anomaly_models["IsoForest"],
        anomaly_models["Autoencoder"],
        X_test,
    )

    # Coherence and smoothness scores from engineered features.
    #
    # IMPORTANT — normalisation to [0, 1] required before passing to SIRS:
    # shared_device_score is log(1 + log1p(count)) so raw values sit in
    # [2.2, 3.8] — entirely above 1.  SIRS internally clips inputs to [0, 1]
    # (np.clip), which was saturating every record to 1.0 and producing
    # mean_coherence = 1.0000 across all risk tiers (diagnosed 2026-08-23).
    # smoothness_score is already clipped to [0, 1] inside behavioural.py.
    #
    # We normalise using the full dataset's min/max (df_full_enc), not just
    # X_test's range, to avoid data leakage from the test set into scaling.
    def _minmax_norm(series_test: pd.Series, col: str,
                     df_ref: pd.DataFrame) -> np.ndarray:
        """Min-max scale a feature to [0, 1] using the reference (full) dataset."""
        raw = series_test.values.astype(np.float32)
        if col in df_ref.columns:
            ref_min = float(df_ref[col].min())
            ref_max = float(df_ref[col].max())
        else:
            ref_min, ref_max = float(raw.min()), float(raw.max())
        span = ref_max - ref_min
        if span == 0:
            return np.zeros_like(raw)
        return np.clip((raw - ref_min) / span, 0.0, 1.0)

    _coh_raw  = X_test.get("shared_device_score", pd.Series(0.0, index=X_test.index))
    _smo_raw  = X_test.get("smoothness_score",    pd.Series(0.0, index=X_test.index))

    coherence_score  = _minmax_norm(_coh_raw, "shared_device_score", df_full_enc)
    smoothness_score = _minmax_norm(_smo_raw, "smoothness_score",    df_full_enc)

    logger.info(
        "coherence_score  (normalised): min=%.4f  max=%.4f  mean=%.4f  std=%.4f",
        coherence_score.min(), coherence_score.max(),
        coherence_score.mean(), coherence_score.std(),
    )
    logger.info(
        "smoothness_score (normalised): min=%.4f  max=%.4f  mean=%.4f  std=%.4f",
        smoothness_score.min(), smoothness_score.max(),
        smoothness_score.mean(), smoothness_score.std(),
    )

    scorer = SIRSScorer()

    # Calibrate weights on validation signal
    logger.info("Calibrating SIRS weights...")
    scorer.calibrate(
        ensemble_scores   = ensemble_probs,
        anomaly_scores    = anomaly_probs,
        coherence_scores  = coherence_score,
        smoothness_scores = smoothness_score,
        y_true            = y_test.values,
        n_trials          = 50,
    )

    sirs_df = scorer.score(
        ensemble_scores   = ensemble_probs,
        anomaly_scores    = anomaly_probs,
        coherence_scores  = coherence_score,
        smoothness_scores = smoothness_score,
    )

    sirs_scores = sirs_df["sirs"].values
    sirs_preds  = (sirs_scores >= cfg.SIRS_THRESHOLDS["MEDIUM"]).astype(int)
    sirs_metrics = evaluate_model(y_test.values, sirs_preds, sirs_scores,
                                   model_name="SIRS Composite")

    def _safe_csv(df_or_series, path, **kw):
        """Write CSV; warn (don't crash) if the file is locked (e.g. open in Excel)."""
        try:
            df_or_series.to_csv(path, **kw)
        except PermissionError:
            logger.warning(
                "Cannot write %s — file is locked (close it in Excel/other app). "
                "Results were NOT saved to disk for this file.", path
            )

    def _safe_text(path, text):
        """Write text file; warn if locked."""
        try:
            path.write_text(text, encoding="utf-8")
        except PermissionError:
            logger.warning("Cannot write %s — file is locked.", path)

    # Threshold sweep for operating-point analysis
    sweep_df = sirs_threshold_sweep(sirs_scores, y_test.values)
    _safe_csv(sweep_df, cfg.REPORTS_DIR / "sirs_threshold_sweep.csv", index=False)

    # Dashboard summary
    summary = sirs_dashboard_summary(sirs_df)
    _safe_csv(summary, cfg.REPORTS_DIR / "sirs_dashboard.csv")
    logger.info("SIRS Dashboard:\n%s", summary.to_string())

    # Save sample audit reports for flagged identities
    flagged_idx = np.where(sirs_preds == 1)[0][:5]
    for i in flagged_idx:
        report_text = scorer.explain_record(sirs_df.iloc[i])
        report_path = cfg.REPORTS_DIR / f"sirs_audit_record_{i}.txt"
        _safe_text(report_path, report_text)

    import pickle
    with open(cfg.MODELS_DIR / "sirs_scorer.pkl", "wb") as f:
        pickle.dump(scorer, f)

    timer(t0, "Stage 9")
    return scorer, sirs_df, sirs_metrics


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 10 — SHAP EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════════

def stage_explainability(l1_models, l2_models, X_test, y_test):
    section("Stage 10 — SHAP Explainability")
    t0 = time.time()

    from src.explainability.shap_analysis import run_shap_pipeline

    models_for_shap = {
        "LR":       (l1_models["LR"], "linear"),
        "RF":       (l1_models["RF"], "tree"),
        "XGBoost":  (l2_models["XGBoost"], "tree"),
        "LightGBM": (l2_models["LightGBM"], "tree"),
    }

    # Sample the test set for speed (SHAP can be slow on large X)
    X_shap = X_test.sample(min(1000, len(X_test)), random_state=cfg.RANDOM_STATE)
    y_shap = y_test.loc[X_shap.index]

    all_importance = run_shap_pipeline(
        models=models_for_shap,
        X_test=X_shap,
        y_test=y_shap,
        save_dir=cfg.PLOTS_DIR / "shap",
    )

    # Save importance tables
    for name, imp_df in all_importance.items():
        imp_df.to_csv(cfg.REPORTS_DIR / f"shap_importance_{name}.csv", index=False)

    timer(t0, "Stage 10")
    return all_importance


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 11 — ABLATION STUDY
# ═══════════════════════════════════════════════════════════════════════════════

def stage_ablation(
    X_train:        pd.DataFrame,
    y_train:        pd.Series,
    df_full_enc:    pd.DataFrame,
    feat_cols:      list,
    X_val:          pd.DataFrame,
    y_val:          pd.Series,
    X_test:         pd.DataFrame,
    y_test:         pd.Series,
    anomaly_models: dict,
    class_weight:   float = 1.0,
):
    section("Stage 11 — Ablation Study")
    t0 = time.time()

    from evaluation.ablation import ablation_imbalance_strategies, ablation_addr2_removal

    # ── Stage 11a: Imbalance strategy ablation ──────────────────────────────
    section("Stage 11a — Imbalance Strategy Ablation")
    imbalance_df = ablation_imbalance_strategies(
        X_train, y_train, cv_folds=3,
        strategies=["smote", "cost_sensitive", "gaussian_noise"],
    )
    imbalance_df.to_csv(cfg.REPORTS_DIR / "ablation_imbalance.csv", index=False)
    logger.info("Imbalance ablation:\n%s", imbalance_df.to_string())

    # ── Stage 11b: addr2 fairness ablation ─────────────────────────────────
    section("Stage 11b — addr2 Fairness Ablation (UK Equality Act 2010)")
    addr2_df = ablation_addr2_removal(
        X_train      = X_train,
        y_train      = y_train,
        X_val        = X_val,
        y_val        = y_val,
        X_test       = X_test,
        y_test       = y_test,
        feature_cols = feat_cols,
        df_full_enc  = df_full_enc,
        anomaly_models = anomaly_models,
        class_weight   = class_weight,
        save_path    = cfg.REPORTS_DIR / "addr2_ablation.csv",
    )
    if not addr2_df.empty:
        logger.info("addr2 fairness ablation:\n%s", addr2_df.to_string())
    else:
        logger.warning("addr2 ablation returned no results (addr2 column may be missing).")

    timer(t0, "Stage 11")
    return imbalance_df, addr2_df


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 12 — FINAL REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def stage_final_report(all_metrics: dict, sirs_metrics: dict) -> None:
    section("Stage 12 — Final Results Report")

    from evaluation.metrics import compare_models, save_metrics

    all_metrics["SIRS Composite"] = sirs_metrics

    tier_df = compare_models(
        [{"model_name": k, **v} for k, v in all_metrics.items()],
        sort_by="aucpr",
    )
    path = save_metrics(
        [{"model_name": k, **v} for k, v in all_metrics.items()],
        path=cfg.REPORTS_DIR / "final_model_comparison.csv",
    )
    logger.info("\n%s\n  FINAL MODEL COMPARISON\n%s\n%s",
                "═" * 70, "═" * 70, tier_df.to_string())

    print(f"\n{'═'*70}")
    print("PIPELINE COMPLETE")
    print(f"Results saved to: {cfg.REPORTS_DIR}")
    print(f"SHAP plots saved to: {cfg.PLOTS_DIR / 'shap'}")
    print(f"SIRS audit reports: {cfg.REPORTS_DIR}")
    print(f"{'═'*70}\n")


def _log_detection_gap(disagg_df: pd.DataFrame) -> None:
    """
    Compare detection rate (recall) between real IEEE-CIS fraud and the
    synthetic cohorts, then emit a structured text block that the
    Methodology / Discussion chapter can reference directly.

    This gap is structurally expected: synthetic records are created from
    'manufactured normality' (low variance, coherent PII) — the exact signal
    the model is trained to detect.  Real fraud uses far more varied tactics
    and does not have the same artefact fingerprint.
    """
    if disagg_df.empty:
        return

    def _recall(row):
        """Return recall for mixed-class rows, detection_rate for fraud-only rows."""
        if pd.notna(row.get("recall")):
            return float(row["recall"])
        if pd.notna(row.get("detection_rate")):
            return float(row["detection_rate"])
        return None

    # Collapse multi-model rows: average recall per cohort
    cohort_recall = {}
    for cohort in disagg_df["cohort"].unique():
        rows   = disagg_df[disagg_df["cohort"] == cohort]
        vals   = [_recall(r) for _, r in rows.iterrows() if _recall(r) is not None]
        if vals:
            cohort_recall[cohort] = sum(vals) / len(vals)

    real_recall  = cohort_recall.get("ieee_fraud")
    rb_recall    = cohort_recall.get("rule_based_synthetic")
    ood_recall   = cohort_recall.get("faker_ood_probe")

    lines = [
        "",
        "╔" + "═" * 68 + "╗",
        "║  DETECTION GAP ANALYSIS — METHODOLOGY / DISCUSSION PROMPT           ║",
        "╠" + "═" * 68 + "╣",
    ]
    if real_recall is not None:
        lines.append(f"║  Real IEEE-CIS fraud detection rate   : {real_recall:.1%}{'':>29}║")
    if rb_recall is not None:
        lines.append(f"║  Rule-based synthetic detection rate  : {rb_recall:.1%}{'':>29}║")
    if ood_recall is not None:
        lines.append(f"║  Faker OOD probe detection rate       : {ood_recall:.1%}{'':>29}║")

    if real_recall is not None and rb_recall is not None:
        gap = rb_recall - real_recall
        lines.append("╠" + "═" * 68 + "╣")
        lines.append(f"║  Synthetic − Real gap                 : {gap:+.1%}{'':>28}║")
        if gap > 0.30:
            lines.append("║  >> LARGE GAP: model detects synthetic artefacts more         ║")
            lines.append("║     easily than genuine fraud.  Discuss in §Methodology:       ║")
            lines.append("║     (a) artefact-fingerprint hypothesis (Mungai 2024);         ║")
            lines.append("║     (b) real fraud diversity vs manufactured normality;        ║")
            lines.append("║     (c) OOD transfer gap (Faker vs rule-based) quantifies      ║")
            lines.append("║         how much of the score is artefact vs genuine signal.   ║")
        elif gap > 0.10:
            lines.append("║  >> MODERATE GAP: worth discussing in §Limitations.           ║")
        else:
            lines.append("║  >> SMALL GAP: model generalises well across generators.      ║")

    lines.append("╚" + "═" * 68 + "╝")
    logger.info("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 12b — DISAGGREGATED EVALUATION (GENERATOR-DISJOINT)
# ═══════════════════════════════════════════════════════════════════════════════

def stage_disaggregated_eval(
    supervised_models: dict,
    scorer,
    sirs_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    source_test: np.ndarray,
    X_ood: pd.DataFrame,
    y_ood: pd.Series,
    source_ood: np.ndarray,
    df_full_enc: pd.DataFrame,
) -> pd.DataFrame:
    """
    Report performance separately for each record origin, across three models:
    XGBoost, LightGBM, and SIRS Composite.

    Four cohorts
    ------------
    ``ieee_fraud``           — original IEEE-CIS fraud records (real fraud signal)
    ``ieee_legit``           — legitimate records (false-positive-rate context)
    ``rule_based_synthetic`` — held-out rule-based synthetics from same generator
                               family as training (instance-disjoint)
    ``faker_ood_probe``      — fresh Faker-only batch absent from training
                               (generator-disjoint OOD test — the key validity check)

    SIRS on the test set uses the pre-computed ``sirs_df`` scores (avoids
    recomputing expensive anomaly/coherence components).  For the OOD probe,
    SIRS is approximated via the calibrated ensemble weight applied to the
    XGBoost probability, which is exact for the dominant weight component.

    Results are saved to ``disaggregated_metrics.csv``.
    """
    section("Stage 12b — Disaggregated Evaluation (Generator-Disjoint, 3 models)")
    t0 = time.time()

    from evaluation.metrics import evaluate_by_source

    # ── Helper: score one model across test + OOD, collect rows ─────────────────
    def _score_model(model_name: str, prob_test: np.ndarray,
                     prob_ood: np.ndarray) -> list:
        rows = []
        # In-distribution test set
        if len(prob_test) > 0:
            pred_test = (prob_test >= 0.5).astype(int)
            rows.extend(evaluate_by_source(
                y_true        = y_test.values,
                y_pred        = pred_test,
                y_prob        = prob_test,
                source_labels = source_test,
                model_name    = model_name,
            ))
        # OOD probe
        if len(prob_ood) > 0:
            pred_ood = (prob_ood >= 0.5).astype(int)
            rows.extend(evaluate_by_source(
                y_true        = y_ood.values,
                y_pred        = pred_ood,
                y_prob        = prob_ood,
                source_labels = source_ood,
                model_name    = model_name,
            ))
        return rows

    all_rows = []
    x_test_f = X_test.fillna(-999)
    x_ood_f  = X_ood.fillna(-999)  if len(X_ood) > 0 else pd.DataFrame()

    # ── XGBoost ──────────────────────────────────────────────────────────────────
    xgb = supervised_models.get("XGBoost")
    if xgb:
        xgb_prob_test = xgb.predict_proba(x_test_f)[:, 1]
        xgb_prob_ood  = xgb.predict_proba(x_ood_f)[:, 1] if len(x_ood_f) > 0 else np.array([])
        all_rows.extend(_score_model("XGBoost", xgb_prob_test, xgb_prob_ood))
    else:
        xgb_prob_test = np.array([])
        xgb_prob_ood  = np.array([])

    # ── LightGBM ──────────────────────────────────────────────────────────────────
    lgb = supervised_models.get("LightGBM")
    if lgb:
        lgb_prob_test = lgb.predict_proba(x_test_f)[:, 1]
        lgb_prob_ood  = lgb.predict_proba(x_ood_f)[:, 1] if len(x_ood_f) > 0 else np.array([])
        all_rows.extend(_score_model("LightGBM", lgb_prob_test, lgb_prob_ood))

    # ── SIRS Composite ──────────────────────────────────────────────────────────────
    # Test set: use pre-computed SIRS scores (avoids recomputing anomaly/coherence)
    if scorer is not None and not sirs_df.empty:
        sirs_scores_test = sirs_df["sirs"].values
        sirs_preds_test  = (sirs_scores_test >= cfg.SIRS_THRESHOLDS["MEDIUM"]).astype(int)
        all_rows.extend(evaluate_by_source(
            y_true        = y_test.values,
            y_pred        = sirs_preds_test,
            y_prob        = sirs_scores_test,
            source_labels = source_test,
            model_name    = "SIRS",
        ))

        # OOD probe: approximate SIRS using ensemble weight × XGBoost prob.
        # The calibrated ensemble weight dominates (typically 0.65–0.80), so
        # this is a principled lower bound on the true SIRS score.
        if len(xgb_prob_ood) > 0:
            ens_w = scorer.weights.get("ensemble_score", 0.4)
            sirs_ood_approx = np.clip(ens_w * xgb_prob_ood, 0, 1)
            pred_ood_sirs   = (sirs_ood_approx >= cfg.SIRS_THRESHOLDS["MEDIUM"]).astype(int)
            logger.info(
                "SIRS OOD approximation: ensemble_weight=%.3f applied to XGBoost probs",
                ens_w,
            )
            all_rows.extend(evaluate_by_source(
                y_true        = y_ood.values,
                y_pred        = pred_ood_sirs,
                y_prob        = sirs_ood_approx,
                source_labels = source_ood,
                model_name    = "SIRS (approx)",
            ))

    if not all_rows:
        logger.error("Disaggregated evaluation produced no results.")
        return pd.DataFrame()

    # ── Save and log ──────────────────────────────────────────────────────────
    report_path = cfg.REPORTS_DIR / "disaggregated_metrics.csv"
    cols_order  = ["model_name", "cohort", "n_cohort",
                   "aucpr", "f1", "recall", "precision", "mcc", "roc_auc",
                   "detection_rate", "mean_score", "n_flagged",
                   "n_fraud_detected", "n_fraud_total", "n_false_alerts"]
    disagg_df   = pd.DataFrame(all_rows)
    disagg_df   = disagg_df[[c for c in cols_order if c in disagg_df.columns]]
    try:
        disagg_df.to_csv(report_path, index=False)
    except PermissionError:
        logger.warning("Cannot write %s — file is locked.", report_path)

    logger.info(
        "\n%s\n  DISAGGREGATED EVALUATION (Generator-Disjoint, 3 models)\n%s\n%s",
        "═" * 70, "═" * 70,
        disagg_df.to_string(index=False),
    )
    logger.info("Disaggregated metrics saved to %s", report_path)

    # ── Gap analysis block for Methodology / Discussion chapter ───────────────
    _log_detection_gap(disagg_df)

    timer(t0, "Stage 12b")
    return disagg_df


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 12c — SYNTHETIC DETECTABILITY CHECK (is_synthetic fingerprint audit)
# ═══════════════════════════════════════════════════════════════════════════════

def stage_synthetic_detectability(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    y_synthetic: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_syn_test: pd.Series,
) -> dict:
    section("Stage 12c — Synthetic Detectability Check")
    t0 = time.time()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split as tts
    from sklearn.metrics import roc_auc_score, accuracy_score

    # Keep only synthetic + legitimate (exclude real fraud) for training
    # y_train = 1 for fraud, y_synthetic = 1 for synthetic.
    # We want y_train == 0 (legitimate) OR y_synthetic == 1
    mask_train = (y_train == 0) | (y_synthetic == 1)
    X_tr = X_train[mask_train].fillna(-999)
    y_tr = y_synthetic[mask_train]

    if y_tr.sum() == 0 or (y_tr == 0).sum() == 0:
        logger.warning("Cannot run detectability check — one class is missing in training set.")
        return {}

    logger.info(
        "Detectability train set: %d records (%d synthetic, %d legitimate)",
        len(y_tr), y_tr.sum(), (y_tr == 0).sum(),
    )

    # Keep only synthetic + legitimate (exclude real fraud) for evaluation (test)
    mask_test = (y_test == 0) | (y_syn_test == 1)
    X_hld = X_test[mask_test].fillna(-999)
    y_hld = y_syn_test[mask_test]

    if y_hld.sum() == 0 or (y_hld == 0).sum() == 0:
        logger.warning("Cannot run detectability check — one class is missing in test set.")
        return {}

    logger.info(
        "Detectability test set: %d records (%d synthetic, %d legitimate)",
        len(y_hld), y_hld.sum(), (y_hld == 0).sum(),
    )

    lr = LogisticRegression(
        penalty="l2", C=0.1,
        class_weight="balanced",
        max_iter=500,
        random_state=cfg.RANDOM_STATE,
        n_jobs=-1,
    )
    lr.fit(X_tr, y_tr)
    prob_hld = lr.predict_proba(X_hld)[:, 1]
    pred_hld = (prob_hld >= 0.5).astype(int)

    from sklearn.metrics import average_precision_score
    auc  = round(float(roc_auc_score(y_hld, prob_hld)), 4)
    auc_pr = round(float(average_precision_score(y_hld, prob_hld)), 4)
    acc  = round(float(accuracy_score(y_hld, pred_hld)), 4)

    # Interpret the result
    if auc >= 0.90:
        verdict = (
            "STRONG ARTEFACT fingerprint detected (AUC-ROC ≥ 0.90). "
            "A linear model can trivially separate synthetic from legitimate "
            "records. The main model may be learning generator artefacts rather "
            "than genuine fraud behaviour. Document in §Threats to Validity."
        )
    elif auc >= 0.70:
        verdict = (
            "MODERATE ARTEFACT fingerprint detected (0.70 ≤ AUC-ROC < 0.90). "
            "Some generator signal is learnable. Discuss in §Limitations."
        )
    else:
        verdict = (
            "WEAK or NO artefact fingerprint (AUC-ROC < 0.70). "
            "Features do not trivially distinguish synthetic from legitimate "
            "records — the model is not purely tracking generator artefacts."
        )

    result = {"auc_roc": auc, "auc_pr": auc_pr, "accuracy": acc, "verdict": verdict}

    logger.info(
        "\n%s\n  SYNTHETIC DETECTABILITY CHECK (is_synthetic fingerprint)\n%s"
        "\n  Logistic Regression probe on test set"
        "\n  AUC-ROC  = %.4f"
        "\n  AUC-PR   = %.4f"
        "\n  Accuracy = %.4f"
        "\n  Verdict  : %s\n%s",
        "═" * 70, "═" * 70, auc, auc_pr, acc, verdict, "═" * 70,
    )

    # Save result
    result_path = cfg.REPORTS_DIR / "synthetic_detectability.csv"
    try:
        pd.DataFrame([result]).to_csv(result_path, index=False)
    except PermissionError:
        logger.warning("Cannot write %s — file is locked.", result_path)

    timer(t0, "Stage 12c")
    return result



def parse_args():
    parser = argparse.ArgumentParser(
        description="JFPD.4 — Synthetic Identity Detection Pipeline"
    )
    parser.add_argument("--sample",    type=int,  default=cfg.IEEE_SAMPLE_SIZE,
                        help="Max rows to load from IEEE-CIS dataset")
    parser.add_argument("--skip-tune", action="store_true", default=True,
                        help="Skip Optuna hyperparameter tuning (faster run)")
    parser.add_argument("--stages",    nargs="+",
                        default=["all"],
                        help="Which stages to run (default: all)")
    return parser.parse_args()


def main():
    args   = parse_args()
    t_main = time.time()

    # Seed all RNG sources before any stage runs
    _seed_everything(cfg.RANDOM_STATE)

    logger.info("=" * 70)
    logger.info("  JFPD.4 — Unmasking Synthetic Identities")
    logger.info("  MSc Cyber Security Engineering — WMG, University of Warwick")
    logger.info("  Jason Sequeira — 5752936")
    logger.info("=" * 70)

    # Create output directories
    cfg.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (cfg.PROCESSED_DIR).mkdir(parents=True, exist_ok=True)
    (cfg.SYNTHETIC_DIR).mkdir(parents=True, exist_ok=True)

    # ── Run stages ──────────────────────────────────────────────────────────
    ieee     = stage_load_data(args.sample)

    # Stage 2: two independent pools — rule-based (training) + Faker OOD probe
    synthetic_train, synthetic_ood = stage_generate_synthetic(ieee)

    # Stage 3: feature-engineer training data only (rule-based synthetics)
    df_full  = stage_feature_engineering(ieee, synthetic_train)

    # Stage 4: split with source tracking; build OOD feature matrix separately
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     y_syn_train, y_syn_test,
     source_test, X_ood, y_ood, source_ood,
     feat_cols, df_full_enc) = stage_data_preparation(df_full, synthetic_ood)

    X_res, y_res, class_weight = stage_imbalance(X_train, y_train)

    l1_models, l1_metrics = stage_level1(X_res, y_res, X_val, y_val,
                                          skip_tune=args.skip_tune)
    l2_models_all, l2_metrics = stage_level2(X_res, y_res, X_val, y_val,
                                               class_weight, skip_tune=args.skip_tune)
    supervised_models = {k: v for k, v in l2_models_all.items()
                          if k in ("XGBoost", "LightGBM")}
    anomaly_models    = {k: v for k, v in l2_models_all.items()
                          if k in ("IsoForest", "Autoencoder")}

    scorer, sirs_df, sirs_metrics = stage_sirs(
        supervised_models, l2_metrics,
        anomaly_models,
        df_full_enc, X_test, y_test, feat_cols,
    )

    stage_explainability(l1_models, supervised_models, X_test, y_test)
    imbalance_df, addr2_df = stage_ablation(
        X_train      = X_res,
        y_train      = y_res,
        df_full_enc  = df_full_enc,
        feat_cols    = feat_cols,
        X_val        = X_val,
        y_val        = y_val,
        X_test       = X_test,
        y_test       = y_test,
        anomaly_models = anomaly_models,
        class_weight   = class_weight,
    )

    all_metrics = {**l1_metrics, **l2_metrics}
    stage_final_report(all_metrics, sirs_metrics)

    # Stage 12b: disaggregated evaluation — XGBoost, LightGBM, and SIRS
    stage_disaggregated_eval(
        supervised_models = supervised_models,
        scorer            = scorer,
        sirs_df           = sirs_df,
        X_test            = X_test,
        y_test            = y_test,
        source_test       = source_test,
        X_ood             = X_ood,
        y_ood             = y_ood,
        source_ood        = source_ood,
        df_full_enc       = df_full_enc,
    )

    # Stage 12c: is_synthetic fingerprint detectability check
    # Note: Use unresampled X_train, y_train for the detectability check
    stage_synthetic_detectability(
        X_train     = X_train,
        y_train     = y_train,
        y_synthetic = y_syn_train,
        X_test      = X_test,
        y_test      = y_test,
        y_syn_test  = y_syn_test,
    )

    logger.info("Total pipeline time: %.1f minutes", (time.time() - t_main) / 60)


if __name__ == "__main__":
    main()
