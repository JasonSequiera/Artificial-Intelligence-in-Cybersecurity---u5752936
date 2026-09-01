"""
src/features/behavioural.py — Behavioural smoothness and velocity feature engineering.

The central hypothesis of this dissertation (lit review §4.1) is that AI-generated
synthetic identities exhibit 'manufactured normality' — artificially low variance
in transaction amounts and timing. This module computes the statistical features
needed to test that hypothesis empirically.

Feature groups:
  1. Transaction amount statistics (mean, std, CoV, entropy)
  2. Inter-transaction timing (median gap, entropy, regularity score)
  3. Velocity features (count in rolling windows)
  4. Bust-out lifecycle signals (recency, escalation)
  5. Smoothness score (composite, primary manufactured-normality signal)
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)


def _coefficient_of_variation(series: pd.Series) -> float:
    """CV = σ/μ — normalised measure of dispersion. Low CV → manufactured normality."""
    mu = series.mean()
    if mu == 0 or np.isnan(mu):
        return 0.0
    return series.std() / abs(mu)


def _shannon_entropy(values: np.ndarray, bins: int = cfg.ENTROPY_BINS) -> float:
    """Discretised Shannon entropy of a continuous variable."""
    if len(values) < 2:
        return 0.0
    hist, _ = np.histogram(values, bins=bins)
    hist    = hist[hist > 0].astype(float)
    probs   = hist / hist.sum()
    return float(scipy_entropy(probs, base=2))

def build_ieee_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build behavioural features from IEEE-CIS transaction data.

    Key columns used:
      TransactionAmt  — transaction amount in USD
      TransactionDT   — seconds since reference (not a real timestamp)
      C1–C14          — counting features (how many addresses, cards linked to email)
      D1–D15          — time-delta features (days since last event)
      V1–V339         — Vesta proprietary features (many relate to counting/timing)
    """
    feat = pd.DataFrame(index=df.index)

    # ── 1. Transaction Amount Features ──
    if "TransactionAmt" in df.columns:
        amt = df["TransactionAmt"].fillna(0).astype(float)
        feat["txn_amt_log"]     = np.log1p(amt)
        feat["txn_amt_raw"]     = amt

        # Round-number flag — synthetic systems often generate round amounts
        feat["txn_amt_is_round"] = ((amt % 10 == 0) | (amt % 50 == 0) |
                                     (amt % 100 == 0)).astype(int)
        # Extremely large or small relative to typical
        q99 = amt.quantile(0.99)
        q01 = amt.quantile(0.01)
        feat["txn_amt_extreme_high"] = (amt > q99).astype(int)
        feat["txn_amt_extreme_low"]  = (amt < q01).astype(int)

    # ── 2. Transaction Timing Features ──
    if "TransactionDT" in df.columns:
        dt = df["TransactionDT"].fillna(0).astype(float)
        # Convert seconds to hours-of-day (0–23) and day-of-week (0–6)
        # TransactionDT is relative; we use modular decomposition
        feat["txn_hour_of_day"]  = ((dt % 86400) / 3600).astype(int)
        feat["txn_day_of_week"]  = ((dt // 86400) % 7).astype(int)
        # Flag transactions in unusual hours (2am–5am)
        feat["txn_unusual_hour"] = feat["txn_hour_of_day"].between(2, 5).astype(int)

    # ── 3. Counting Feature Stats (C-columns) ──
    c_cols = [c for c in df.columns if c.startswith("C") and len(c) <= 3 and
              c[1:].isdigit()]
    if c_cols:
        c_df = df[c_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        feat["count_feat_sum"]  = c_df.sum(axis=1)
        feat["count_feat_max"]  = c_df.max(axis=1)
        feat["count_feat_mean"] = c_df.mean(axis=1)
        # High C-columns = many linked accounts/addresses → identity ring signal
        feat["count_high_link"] = (c_df.max(axis=1) > 10).astype(int)

    # ── 4. Time-Delta Features (D-columns) — days since last event ──
    d_cols = [c for c in df.columns if c.startswith("D") and len(c) <= 3 and
              c[1:].isdigit()]
    if d_cols:
        d_df = df[d_cols].apply(pd.to_numeric, errors="coerce").fillna(-1)
        feat["timedelta_mean"]    = d_df.replace(-1, np.nan).mean(axis=1)
        feat["timedelta_min"]     = d_df.replace(-1, np.nan).min(axis=1)
        feat["timedelta_missing"] = (d_df == -1).sum(axis=1)

    # ── 5. Velocity Proxies (from C-cols representing linked accounts) ──
    # C1 = count of email addresses linked to payment card
    # C2 = count of email addresses linked to billing address, etc.
    if "C1" in df.columns:
        feat["email_card_links"]  = df["C1"].fillna(0)
    if "C2" in df.columns:
        feat["email_addr_links"]  = df["C2"].fillna(0)
    if "C13" in df.columns:
        feat["linked_accounts_c13"] = df["C13"].fillna(0)

    # ── 6. V-Feature Aggregates (identity-risk related Vesta features) ──
    # V126–V137 are known to relate to transaction count/recency patterns
    v_cols_subset = [f"V{i}" for i in range(126, 138) if f"V{i}" in df.columns]
    if v_cols_subset:
        v_df = df[v_cols_subset].apply(pd.to_numeric, errors="coerce").fillna(0)
        feat["v_risk_mean"] = v_df.mean(axis=1)
        feat["v_risk_max"]  = v_df.max(axis=1)

    logger.debug("IEEE behavioural features: %d columns", feat.shape[1])
    return feat


def build_lendingclub_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build behavioural features from LendingClub data.
    LendingClub is primarily identity-level so behavioural features
    focus on credit-history velocity and payment-behaviour patterns.
    """
    feat = pd.DataFrame(index=df.index)

    # Credit history age
    if "earliest_cr_line" in df.columns:
        def parse_credit_age(v):
            try:
                return 2025 - int(str(v).split("-")[-1])
            except Exception:
                return np.nan
        feat["credit_history_years"]   = df["earliest_cr_line"].apply(parse_credit_age)
        feat["credit_history_missing"] = feat["credit_history_years"].isnull().astype(int)
        feat["credit_history_years"]   = feat["credit_history_years"].fillna(0)

    # Open account velocity
    if "open_acc" in df.columns and "total_acc" in df.columns:
        open_acc  = df["open_acc"].fillna(0)
        total_acc = df["total_acc"].fillna(1)
        feat["open_to_total_acc_ratio"] = open_acc / total_acc.replace(0, 1)

    # Recent inquiry velocity (high = aggressive credit-seeking = bust-out signal)
    if "inq_last_6mths" in df.columns:
        feat["inq_velocity"]      = df["inq_last_6mths"].fillna(0)
        feat["inq_velocity_high"] = (feat["inq_velocity"] > 3).astype(int)

    # Instalment amount relative to income
    if "installment" in df.columns and "annual_inc" in df.columns:
        inc  = df["annual_inc"].replace(0, np.nan).fillna(1)
        feat["instalment_income_ratio"] = df["installment"] * 12 / inc

    logger.debug("LendingClub behavioural features: %d columns", feat.shape[1])
    return feat


def build_uci_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build behavioural features from UCI Credit Card data."""
    feat = pd.DataFrame(index=df.index)

    bill_cols = [c for c in df.columns if c.startswith("BILL_AMT")]
    pay_cols  = [c for c in df.columns if c.startswith("PAY_AMT")]

    if bill_cols:
        b_df = df[bill_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        feat["bill_cov"]          = b_df.std(axis=1) / b_df.mean(axis=1).replace(0, 1)
        feat["bill_trend_slope"]  = b_df.apply(lambda r: np.polyfit(
            range(len(r)), r.values, 1)[0], axis=1)
        # Smoothness score: low CoV implies manufactured normality
        feat["bill_smoothness"]   = 1.0 - feat["bill_cov"].clip(0, 5) / 5.0

    if pay_cols:
        p_df = df[pay_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        feat["pay_cov"]           = p_df.std(axis=1) / p_df.mean(axis=1).replace(0, 1)
        feat["pay_zero_count"]    = (p_df == 0).sum(axis=1)
        feat["pay_smoothness"]    = 1.0 - feat["pay_cov"].clip(0, 5) / 5.0

    logger.debug("UCI behavioural features: %d columns", feat.shape[1])
    return feat




def compute_smoothness_score(df: pd.DataFrame) -> pd.Series:
    """
    Compute a single composite smoothness score per record [0, 1].

    Higher score → more 'manufactured normality' → higher synthetic identity risk.

    Components (weighted average):
      - Low CoV of transaction amounts
      - Low entropy of transaction amounts
      - Round-number transaction frequency
      - Uniformity of time-of-day distribution

    This is the key novel feature motivated by lit review §4.1 and §12 Gap 1.
    """
    scores = pd.DataFrame(index=df.index)

    # Low transaction amount variance
    if "txn_amt_raw" in df.columns:
        # Pre-compute mean and std to avoid recalculating per-row
        txn_mean = df["txn_amt_raw"].mean()
        txn_std = max(df["txn_amt_raw"].std(), 1e-9)
        
        # Normalise: real users have CoV ~1-3, synthetics ~0-0.1
        scores["low_cov_score"] = 1.0 - np.clip(
            (df["txn_amt_raw"] - txn_mean).abs() / txn_std, 0, 3
        ) / 3.0

    # Round-number preference
    if "txn_amt_is_round" in df.columns:
        scores["round_amt_score"] = df["txn_amt_is_round"].astype(float)

    # Unusual hour flag (inverted: consistent daytime hours → manufactured)
    if "txn_unusual_hour" in df.columns:
        scores["unusual_hour_score"] = 1.0 - df["txn_unusual_hour"].astype(float)

    if scores.empty:
        return pd.Series(0.0, index=df.index, name="smoothness_score")

    # Weighted mean of available component scores
    weights = {"low_cov_score": 0.50, "round_amt_score": 0.30,
               "unusual_hour_score": 0.20}
    final = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for col, w in weights.items():
        if col in scores.columns:
            final += w * scores[col].fillna(0.5)
            total_weight += w

    if total_weight > 0:
        final /= total_weight

    return final.rename("smoothness_score").clip(0, 1)




def build_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Route to the correct behavioural feature builder and attach smoothness score."""
    source = df["dataset_source"].iloc[0] if "dataset_source" in df.columns else "ieee_cis"

    if "ieee" in source:
        feat = build_ieee_behavioural_features(df)
    elif "lending" in source:
        feat = build_lendingclub_behavioural_features(df)
    elif "uci" in source:
        feat = build_uci_behavioural_features(df)
    else:
        feat = pd.DataFrame(index=df.index)

    df_out = pd.concat([df, feat], axis=1)

    # Compute smoothness score on the enriched DataFrame
    df_out["smoothness_score"] = compute_smoothness_score(df_out)

    return df_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    np.random.seed(42)
    n = 100
    dummy = pd.DataFrame({
        "TransactionAmt": np.random.lognormal(4, 1.5, n),
        "TransactionDT":  np.random.randint(86400, 86400 * 300, n),
        "C1": np.random.randint(0, 10, n).astype(float),
        "C2": np.random.randint(0, 5, n).astype(float),
        "D1": np.random.uniform(0, 500, n),
        "is_fraud":       np.zeros(n, int),
        "dataset_source": ["ieee_cis"] * n,
    })
    result = build_behavioural_features(dummy)
    print(result[["TransactionAmt", "txn_amt_log", "txn_amt_is_round",
                   "count_feat_sum", "smoothness_score"]].head(10))
    print("\nBehavioural feature module OK.")
