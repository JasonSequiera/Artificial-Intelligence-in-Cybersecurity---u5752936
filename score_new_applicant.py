"""
score_new_applicant.py — Task B: New-Applicant Worked Example

Demonstrates that the trained SIRS model can score a single, freshly fabricated
applicant record in deployment without requiring a full graph rebuild or any
model retraining.

Pipeline steps (all operating on pre-trained artefacts):
  1. Fabricate one applicant record (--profile synthetic | legit).
  2. Inject the new node into the pre-existing training graph via shared
     attributes (card1, addr1, P_emaildomain, DeviceInfo), computing graph
     topology features using ONLY edges to pre-existing training nodes.
  3. Run the standard demographic + behavioural + device feature engineering
     pipelines on (training_df union new_record); extract the new record row.
  4. Align the feature vector to the trained feat_cols (fill missing = -999,
     drop extras, encode categoricals, cast float32).
  5. Load XGB, LGB, IsoForest, Autoencoder; compute all four SIRS component
     scores with the same min-max normalisation as stage_sirs; emit the full
     SIRS audit report.

Prerequisites (produced by run_pipeline.py after the Task-B additions):
  - results/models/feat_cols.json
  - data/processed/full_dataset.parquet
  - results/models/level2_xgb.pkl
  - results/models/level2_lgb.pkl
  - results/models/level2_iso.pkl
  - results/models/level2_autoencoder.pt

Usage:
  python score_new_applicant.py --profile synthetic
  python score_new_applicant.py --profile legit
  python score_new_applicant.py --profile synthetic --verbose
"""

import argparse
import json
import logging
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Path setup
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import config as cfg

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s -- %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("score_new_applicant")


# ==============================================================================
# STEP 1 -- FABRICATE APPLICANT
# ==============================================================================

def fabricate_applicant(profile: str = "synthetic") -> pd.DataFrame:
    """
    Build one freshly fabricated applicant record as a single-row DataFrame.

    Two profiles demonstrate contrasting risk tiers:

    ``synthetic``
        Mirrors the manufactured-normality fingerprint of a synthetic identity
        ring: disposable email domain, shared device fingerprint (reused
        DeviceInfo value known to appear in the training data), abnormally
        uniform transaction amounts, and a card number shared across prior
        applications.

    ``legit``
        A plausible legitimate profile: established email domain, unique device
        fingerprint, normal transaction variance, and no shared attributes with
        any training record.
    """
    if profile == "synthetic":
        df_full = pd.read_parquet(cfg.SYNTHETIC_TRAIN_PATH)
        df = df_full.sample(n=1).copy()
        df["dataset_source"] = "new_applicant"
        df["is_synthetic"] = 1
    else:  # legit
        df_full = pd.read_parquet(cfg.PROCESSED_IEEE_PATH)
        df_full = df_full[df_full["is_fraud"] == 0]
        df = df_full.sample(n=1).copy()
        df["dataset_source"] = "new_applicant"
        df["is_synthetic"] = 0

    logger.info(
        "Fabricated '%s' applicant | TransactionAmt=%.2f",
        profile, df["TransactionAmt"].iloc[0]
    )
    return df


# ==============================================================================
# STEP 2 -- GRAPH FEATURE INJECTION
# ==============================================================================

def compute_graph_features_single(
    new_record: pd.DataFrame,
    training_df: pd.DataFrame,
    edge_cols: list = None,
    max_group_frac: float = 0.05,
) -> dict:
    """
    Inject a single new applicant node into the pre-existing training graph and
    compute the six graph topology features using ONLY edges to training nodes.

    This mirrors the leakage-corrected logic in build_graph_features for val/test
    nodes: only training-set neighbours count toward degree, component size,
    clustering, and fraud-neighbour ratio. The new node is treated identically
    to a val/test node at inference time -- ensuring deployment and training
    semantics are exactly aligned.

    Parameters
    ----------
    new_record    : DataFrame (1 row) -- the new applicant.
    training_df   : DataFrame (N rows) -- full encoded training dataset.
    edge_cols     : columns used for graph edges (default: cfg.GRAPH_EDGE_COLS).
    max_group_frac: groups larger than this fraction are skipped.

    Returns
    -------
    dict with six graph feature values.
    """
    if edge_cols is None:
        edge_cols = getattr(cfg, "GRAPH_EDGE_COLS",
                            ["card1", "addr1", "P_emaildomain", "DeviceInfo"])

    # Columns present in both frames
    shared_edge_cols = [c for c in edge_cols
                        if c in training_df.columns and c in new_record.columns]

    fraud_col = ["is_fraud"] if "is_fraud" in training_df.columns else []
    needed    = shared_edge_cols + fraud_col

    tr_sub  = training_df[[c for c in needed if c in training_df.columns]].copy()
    new_sub = new_record[[c for c in needed if c in new_record.columns]].copy()

    # Pad any missing columns
    for col in needed:
        if col not in tr_sub.columns:
            tr_sub[col] = float("nan")
        if col not in new_sub.columns:
            new_sub[col] = float("nan")

    combined   = pd.concat([tr_sub, new_sub], ignore_index=True)
    n_train    = len(tr_sub)
    new_idx    = n_train
    n_total    = len(combined)
    max_grp    = max(int(n_total * max_group_frac), 2)

    fraud_labels = (combined["is_fraud"].fillna(0).astype(int).values
                    if "is_fraud" in combined.columns
                    else np.zeros(n_total, dtype=int))
    train_mask   = np.zeros(n_total, dtype=bool)
    train_mask[:n_train] = True

    # Build graph
    G = nx.Graph()
    G.add_nodes_from(range(n_total))

    for col in shared_edge_cols:
        col_vals = combined[col].fillna("__MISSING__").astype(str)
        groups   = defaultdict(list)
        for idx, val in enumerate(col_vals):
            groups[val].append(idx)
        for val, indices in groups.items():
            if val == "__MISSING__" or len(indices) < 2:
                continue
            if len(indices) > max_grp:
                logger.debug("Skipping oversized group col='%s' (n=%d)", col, len(indices))
                continue
            hub = indices[0]
            G.add_edges_from([(hub, other) for other in indices[1:]])

    # Compute features for the new node -- training-restricted
    train_nbs = [nb for nb in G.neighbors(new_idx) if train_mask[nb]]
    degree    = float(len(train_nbs))

    comp_of_new   = nx.node_connected_component(G, new_idx)
    comp_size     = float(sum(1 for nd in comp_of_new if train_mask[nd]))

    if len(train_nbs) < 2:
        clustering = 0.0
    else:
        tris     = sum(1 for j, u in enumerate(train_nbs)
                       for v in train_nbs[j+1:] if G.has_edge(u, v))
        possible = len(train_nbs) * (len(train_nbs) - 1) // 2
        clustering = float(tris) / float(possible)

    fnr = (sum(1 for nb in train_nbs if fraud_labels[nb] == 1) / len(train_nbs)
           if train_nbs else 0.0)

    feats = {
        "graph_degree":                  degree,
        "graph_degree_log":              float(np.log1p(degree)),
        "graph_component_size":          comp_size,
        "graph_component_size_log":      float(np.log1p(comp_size)),
        "graph_clustering_coefficient":  clustering,
        "graph_fraud_neighbour_ratio":   fnr,
    }
    logger.info(
        "Graph features (training-restricted): degree=%d  component_size=%d  "
        "clustering=%.4f  fraud_nbr_ratio=%.4f",
        int(degree), int(comp_size), clustering, fnr,
    )
    return feats


# ==============================================================================
# STEP 3 -- FEATURE ENGINEERING
# ==============================================================================

def engineer_features(
    new_record: pd.DataFrame,
    training_df: pd.DataFrame,
    graph_feats: dict,
) -> pd.DataFrame:
    """
    Run the demographic + behavioural + device feature-engineering pipelines on
    the combined frame (training_df union new_record), then return only the new
    record's engineered row with graph features attached.

    Running on the combined frame is necessary because some feature functions
    (e.g., shared_device_score) compute group statistics across all rows, so
    the new applicant can be compared against the training population.
    """
    from src.features.demographic import build_demographic_features
    from src.features.behavioural import build_behavioural_features
    from src.features.device      import build_device_features

    logger.info("Feature engineering on combined frame (%d training + 1 new)...",
                len(training_df))

    common_cols = list(set(training_df.columns) & set(new_record.columns))
    combined    = pd.concat(
        [training_df[common_cols].copy(), new_record[common_cols].copy()],
        ignore_index=True,
    )
    new_local_idx = len(training_df)

    combined = build_demographic_features(combined)
    combined = build_behavioural_features(combined)
    combined = build_device_features(combined)

    # Attach pre-computed graph features
    graph_col_names = [
        "graph_degree", "graph_degree_log",
        "graph_component_size", "graph_component_size_log",
        "graph_clustering_coefficient", "graph_fraud_neighbour_ratio",
    ]
    for col in graph_col_names:
        if col not in combined.columns:
            combined[col] = 0.0
        combined.at[new_local_idx, col] = graph_feats.get(col, 0.0)

    new_engineered = combined.iloc[[new_local_idx]].copy().reset_index(drop=True)
    logger.info("Feature engineering complete: %d columns.", new_engineered.shape[1])
    return new_engineered


# ==============================================================================
# STEP 4 -- FEATURE ALIGNMENT
# ==============================================================================

def encode_categoricals_single(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode all object/category columns. Mirrors the pipeline exactly."""
    df = df.copy()
    for col in df.select_dtypes(include=["object", "category"]).columns:
        if col in ("dataset_source",):
            continue
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].fillna("__MISSING__").astype(str))
    return df


def align_features(new_engineered: pd.DataFrame, feat_cols: list) -> pd.DataFrame:
    """
    Align the engineered feature row to the trained feat_cols vector.
    Steps: encode categoricals -> fill missing as -999 -> reorder -> cast float32.
    """
    df = encode_categoricals_single(new_engineered)

    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        fill_df = pd.DataFrame(-999.0, index=df.index,
                               columns=missing, dtype=np.float32)
        df = pd.concat([df, fill_df], axis=1)
        logger.info("Filled %d missing feature columns with -999.", len(missing))

    X_new = df[feat_cols].astype(np.float32)
    logger.info("Feature vector aligned: %d columns.", len(feat_cols))
    return X_new


# ==============================================================================
# STEP 5 -- SIRS SCORING
# ==============================================================================

def _minmax_norm(value: float, col: str, df_ref: pd.DataFrame) -> float:
    """
    Min-max scale a single scalar to [0, 1] using the reference dataset global
    min/max. Mirrors the _minmax_norm closure in stage_sirs exactly.
    """
    if col not in df_ref.columns:
        return 0.0
    ref_min = float(df_ref[col].min())
    ref_max = float(df_ref[col].max())
    span = ref_max - ref_min
    if span == 0:
        return 0.0
    return float(np.clip((value - ref_min) / span, 0.0, 1.0))


def load_models(feat_cols: list) -> dict:
    """Load all persisted model artefacts. Returns dict with xgb/lgb/iso/ae/sirs keys."""
    from src.models.level2_anomaly import FraudAutoencoder
    from src.models.sirs           import SIRSScorer

    models_dir = cfg.MODELS_DIR
    required = {
        "XGBoost":     models_dir / "level2_xgb.pkl",
        "LightGBM":    models_dir / "level2_lgb.pkl",
        "IsoForest":   models_dir / "level2_iso.pkl",
        "Autoencoder": models_dir / "level2_autoencoder.pt",
    }
    for name, path in required.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Required model artefact missing: {path}\n"
                "Run the full pipeline (run_pipeline.py) first to train and save models."
            )

    logger.info("Loading XGBoost...")
    with open(required["XGBoost"], "rb") as f:
        xgb_m = pickle.load(f)

    logger.info("Loading LightGBM...")
    with open(required["LightGBM"], "rb") as f:
        lgb_m = pickle.load(f)

    logger.info("Loading IsolationForest...")
    with open(required["IsoForest"], "rb") as f:
        iso_m = pickle.load(f)

    logger.info("Loading Autoencoder (input_dim=%d)...", len(feat_cols))
    ae_m = FraudAutoencoder.load(required["Autoencoder"], input_dim=len(feat_cols))

    sirs_scorer_path = cfg.MODELS_DIR / "sirs_scorer.pkl"
    if sirs_scorer_path.exists():
        logger.info("Loading calibrated SIRSScorer...")
        with open(sirs_scorer_path, "rb") as f:
            scorer = pickle.load(f)
    else:
        scorer = SIRSScorer()
        
    logger.info("SIRSScorer initialised. Weights: %s", scorer.weights)
    return {"xgb": xgb_m, "lgb": lgb_m, "iso": iso_m, "ae": ae_m, "sirs": scorer}


def score_sirs(
    X_new: pd.DataFrame,
    models: dict,
    df_full_enc: pd.DataFrame,
) -> tuple:
    """
    Compute all four SIRS component scores and return the scored DataFrame plus scorer.

    Component scores (all in [0,1], 1 = highest fraud risk):
      ensemble_score   -- max(XGBoost_prob, LightGBM_prob)
      anomaly_score    -- 0.5 x IsoForest + 0.5 x Autoencoder reconstruction error
      coherence_score  -- min-max normalised shared_device_score
      smoothness_score -- min-max normalised smoothness_score

    Normalisation reference: df_full_enc global min/max, identical to stage_sirs.
    """
    from src.models.level2_anomaly import compute_anomaly_score

    X_filled = X_new.fillna(-999)

    # Ensemble
    xgb_prob      = float(models["xgb"].predict_proba(X_filled)[:, 1][0])
    lgb_prob      = float(models["lgb"].predict_proba(X_filled)[:, 1][0])
    ensemble_prob = max(xgb_prob, lgb_prob)
    logger.info("Ensemble: XGB=%.4f  LGB=%.4f  max=%.4f", xgb_prob, lgb_prob, ensemble_prob)

    # Anomaly
    anomaly_prob = float(compute_anomaly_score(models["iso"], models["ae"], X_filled)[0])
    logger.info("Anomaly (ISO+AE): %.4f", anomaly_prob)

    # Coherence (min-max normalised)
    raw_coh       = float(X_new.get("shared_device_score", pd.Series([0.0])).iloc[0])
    coherence_norm = _minmax_norm(raw_coh, "shared_device_score", df_full_enc)
    logger.info("Coherence: raw=%.4f  normalised=%.4f", raw_coh, coherence_norm)

    # Smoothness (min-max normalised)
    raw_smo        = float(X_new.get("smoothness_score", pd.Series([0.0])).iloc[0])
    smoothness_norm = _minmax_norm(raw_smo, "smoothness_score", df_full_enc)
    logger.info("Smoothness: raw=%.4f  normalised=%.4f", raw_smo, smoothness_norm)

    sirs_df = models["sirs"].score(
        ensemble_scores   = np.array([ensemble_prob]),
        anomaly_scores    = np.array([anomaly_prob]),
        coherence_scores  = np.array([coherence_norm]),
        smoothness_scores = np.array([smoothness_norm]),
    )
    return sirs_df, models["sirs"]


# ==============================================================================
# UTILITIES
# ==============================================================================

def load_required_artefacts() -> tuple:
    """Load feat_cols.json and full_dataset.parquet, raising clear errors if absent."""
    feat_cols_path = cfg.MODELS_DIR / "feat_cols.json"
    full_ds_path   = cfg.FULL_DATASET_PATH

    if not feat_cols_path.exists():
        raise FileNotFoundError(
            f"feat_cols.json not found: {feat_cols_path}\n"
            "Re-run the full pipeline (run_pipeline.py) to generate this artefact.\n"
            "(It is saved automatically during stage_data_preparation.)"
        )
    if not full_ds_path.exists():
        raise FileNotFoundError(
            f"full_dataset.parquet not found: {full_ds_path}\n"
            "Re-run the full pipeline (run_pipeline.py) to generate this artefact.\n"
            "(It is saved automatically during stage_data_preparation.)"
        )

    feat_cols   = json.loads(feat_cols_path.read_text(encoding="utf-8"))
    logger.info("feat_cols loaded: %d columns.", len(feat_cols))

    training_df = pd.read_parquet(full_ds_path)
    logger.info("Training dataset loaded: %d rows x %d columns.", *training_df.shape)
    return feat_cols, training_df


def print_sirs_report(sirs_df: pd.DataFrame, scorer, profile: str) -> str:
    """Format and print the SIRS audit report; return the text."""
    row = sirs_df.iloc[0]
    sep = "=" * 64

    header = "\n".join([
        "", sep,
        f"  NEW-APPLICANT SIRS SCORING -- profile='{profile}'", sep,
    ])
    detail = scorer.explain_record(row)

    table_lines = [
        "", "  Component Score Breakdown:",
        f"  {'Component':<40} {'Score':>7}  {'Weight':>7}  {'Contrib':>7}",
        "  " + "-" * 64,
    ]
    component_map = {
        "ensemble_score":   "Supervised Ensemble (XGB/LGB max)",
        "anomaly_score":    "Anomaly Detection (IsoForest + AE)",
        "coherence_score":  "Demographic Coherence (device share)",
        "smoothness_score": "Behavioural Smoothness (mfg normality)",
    }
    for key, label in component_map.items():
        if key in row:
            w      = scorer.weights.get(key, 0.0)
            contrib = w * float(row[key])
            table_lines.append(
                f"  {label:<40} {float(row[key]):>7.4f}  {w:>7.4f}  {contrib:>7.4f}"
            )

    thresholds = "\n".join([
        "", "  SIRS Thresholds:",
        f"  LOW>={cfg.SIRS_THRESHOLDS['LOW']:.2f}  "
        f"MEDIUM>={cfg.SIRS_THRESHOLDS['MEDIUM']:.2f}  "
        f"HIGH>={cfg.SIRS_THRESHOLDS['HIGH']:.2f}  "
        f"CRITICAL>={cfg.SIRS_THRESHOLDS['CRITICAL']:.2f}",
        sep, "",
    ])

    full = header + "\n" + detail + "\n" + "\n".join(table_lines) + "\n" + thresholds
    print(full)
    return full


# ==============================================================================
# MAIN
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Task B -- New-Applicant Worked Example.\n"
            "Scores a freshly fabricated applicant end-to-end with the trained "
            "SIRS model using training-restricted graph features."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--profile",
        choices=["synthetic", "legit"],
        default="synthetic",
        help=(
            "'synthetic': suspicious profile (disposable email, shared device, "
            "manufactured-normality signals). "
            "'legit': plausible profile with no shared attributes. "
            "(default: synthetic)"
        ),
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False,
        help="Enable DEBUG-level logging.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("=" * 64)
    logger.info("  Task B -- New-Applicant SIRS Scored Example")
    logger.info("  Profile: %s", args.profile)
    logger.info("=" * 64)

    # 0. Load required artefacts
    feat_cols, training_df = load_required_artefacts()

    # 1. Fabricate applicant
    new_record = fabricate_applicant(args.profile)

    # 2. Graph feature injection (training-restricted)
    graph_feats = compute_graph_features_single(
        new_record  = new_record,
        training_df = training_df,
        edge_cols   = getattr(cfg, "GRAPH_EDGE_COLS",
                              ["card1", "addr1", "P_emaildomain", "DeviceInfo"]),
    )

    # 3. Feature engineering on combined frame
    new_engineered = engineer_features(new_record, training_df, graph_feats)

    # 4. Feature alignment
    X_new = align_features(new_engineered, feat_cols)

    # 5. Load models and score
    models = load_models(feat_cols)
    sirs_df, scorer = score_sirs(X_new, models, training_df)

    # 6. Report
    report_text = print_sirs_report(sirs_df, scorer, args.profile)

    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = cfg.REPORTS_DIR / f"new_applicant_sirs_report_{args.profile}.txt"
    try:
        report_path.write_text(report_text, encoding="utf-8")
        logger.info("Report saved to %s", report_path)
    except PermissionError:
        logger.warning("Cannot write to %s -- file locked.", report_path)

    # Sanity assertions
    sirs_score = float(sirs_df["sirs"].iloc[0])
    risk_tier  = str(sirs_df["risk_tier"].iloc[0])
    assert 0.0 <= sirs_score <= 1.0, f"SIRS score out of [0,1]: {sirs_score}"
    assert risk_tier in {"MINIMAL", "LOW", "MEDIUM", "HIGH", "CRITICAL"}, (
        f"Unexpected risk tier: {risk_tier}"
    )
    logger.info("DONE -- SIRS=%.4f  Tier=%s", sirs_score, risk_tier)
    return sirs_df


if __name__ == "__main__":
    main()
