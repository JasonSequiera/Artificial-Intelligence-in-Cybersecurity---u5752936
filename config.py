"""
config.py — Central configuration for the JFPD.4 Synthetic Identity Detection pipeline.
All file paths, hyperparameters, and toggles live here so nothing is hard-coded elsewhere.
"""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
PLOTS_DIR = RESULTS_DIR / "plots"
REPORTS_DIR = RESULTS_DIR / "reports"

IEEE_TRANSACTION_PATH = DATA_DIR / "train_transaction.csv"
IEEE_IDENTITY_PATH    = DATA_DIR / "train_identity.csv"
UCI_CREDIT_PATH       = DATA_DIR / "default of credit card clients.xls"
LENDING_ACCEPTED_PATH = DATA_DIR / "accepted_2007_to_2018q4.csv" / "accepted_2007_to_2018Q4.csv"
LENDING_REJECTED_PATH = DATA_DIR / "rejected_2007_to_2018q4.csv" / "rejected_2007_to_2018Q4.csv"

PROCESSED_DIR        = ROOT_DIR / "data" / "processed"
SYNTHETIC_DIR        = ROOT_DIR / "data" / "synthetic"

PROCESSED_IEEE_PATH  = PROCESSED_DIR / "ieee_processed.parquet"
PROCESSED_UCI_PATH   = PROCESSED_DIR / "uci_processed.parquet"
PROCESSED_LC_PATH    = PROCESSED_DIR / "lendingclub_processed.parquet"
SYNTHETIC_PATH       = SYNTHETIC_DIR / "synthetic_identities.parquet"

# Training uses rule-based synthetics only; Faker batch is kept as an OOD probe.
SYNTHETIC_TRAIN_PATH = SYNTHETIC_DIR / "synthetic_train_rulebased.parquet"
SYNTHETIC_OOD_PATH   = SYNTHETIC_DIR / "synthetic_ood_faker.parquet"
N_SYNTHETIC_OOD      = 3_000
FULL_DATASET_PATH    = PROCESSED_DIR / "full_dataset.parquet"

IEEE_SAMPLE_SIZE   = 200_000
LC_SAMPLE_SIZE     = 100_000
RANDOM_STATE       = 42

N_SYNTHETIC        = 15_000
BEHAVIOUR_SMOOTH_SIGMA = 0.02
USE_GPT_GENERATION = False
OPENAI_API_KEY     = os.getenv("OPENAI_API_KEY", "")

EMAIL_DOMAINS_LEGIT = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
    "protonmail.com", "icloud.com", "aol.com",
}
SUSPICIOUS_EMAIL_DOMAINS = {"mailinator.com", "guerrillamail.com", "tempmail.com",
                             "10minutemail.com", "throwaway.email"}

VELOCITY_WINDOWS  = [1, 7, 30]
ENTROPY_BINS      = 10

TEST_SIZE    = 0.20
VAL_SIZE     = 0.15   # fraction of the training remainder

IMBALANCE_STRATEGY  = "cost_sensitive"   # "smote" | "smote_gan" | "cost_sensitive"
SMOTE_K_NEIGHBORS   = 5
GAN_EPOCHS          = 100
GAN_LATENT_DIM      = 32
GAUSSIAN_NOISE_STD  = 0.01
SYNTHETIC_AUGMENT_RATIO = 0.08   # 8% augmentation ratio per Shan (2023)

LR_PARAMS = {
    "penalty": "l2",
    "C": 1.0,
    "class_weight": "balanced",
    "max_iter": 1000,
    "random_state": RANDOM_STATE,
}

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 18,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

XGB_OPTUNA_TRIALS  = 50
XGB_BASE_PARAMS = {
    "tree_method": "hist",
    "eval_metric": "aucpr",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

LGB_OPTUNA_TRIALS  = 50
LGB_BASE_PARAMS = {
    "objective": "binary",
    "metric": "average_precision",
    "verbosity": -1,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

IF_CONTAMINATION     = "auto"
AUTOENCODER_EPOCHS   = 50
AUTOENCODER_HIDDEN   = [128, 64, 32, 64, 128]  # Symmetric encoder-decoder
AUTOENCODER_LR       = 1e-3
AUTOENCODER_BATCH    = 256
RECONSTRUCTION_PERCENTILE = 95  # Flag top X% reconstruction errors as anomalous

# Edges: identities sharing any of these columns are linked in the graph.
GRAPH_EDGE_COLS = ["card1", "addr1", "P_emaildomain", "DeviceInfo"]

# Initial weights — Bayesian-calibrated during training via Optuna.
SIRS_WEIGHTS = {
    "ensemble_score":   0.40,
    "anomaly_score":    0.30,
    "coherence_score":  0.20,
    "smoothness_score": 0.10,
}
SIRS_THRESHOLDS = {
    "LOW":      0.25,
    "MEDIUM":   0.50,
    "HIGH":     0.70,
    "CRITICAL": 0.85,
}

PRIMARY_METRIC  = "aucpr"
METRICS         = ["aucpr", "f1", "recall", "mcc", "roc_auc", "precision"]
CV_FOLDS        = 5

SHAP_MAX_DISPLAY  = 30
SHAP_SAMPLE_SIZE  = 500
TOP_FEATURES_N    = 20

# UK Equality Act 2010 — protected attribute proxies flagged for compliance review.
PROTECTED_PROXIES = [
    "SEX", "EDUCATION", "AGE",
    "addr2",                      # IEEE country code — potential nationality proxy
    "zip_code", "addr_state",
]

LOG_LEVEL = "INFO"
LOG_FILE  = RESULTS_DIR / "pipeline.log"
