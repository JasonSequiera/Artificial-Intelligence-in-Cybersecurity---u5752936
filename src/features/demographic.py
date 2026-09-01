"""
src/features/demographic.py — Demographic coherence feature engineering.

Computes features that capture *internal inconsistency* in an identity profile —
the signals that differentiate AI-generated 'manufactured normality' from genuinely
messy human data (lit review §4.1, Yachamaneni et al. 2023).

Key feature groups:
  1. Name / email alignment score
  2. Age / employment plausibility
  3. Email domain risk (free vs disposable vs corporate)
  4. Geographic coherence (postcode / address / distance)
  5. Cross-field consistency flags
"""

import logging
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)




def _email_domain(email: str) -> str:
    """Extract domain from an email string."""
    if not isinstance(email, str) or "@" not in email:
        return "unknown"
    return email.split("@")[-1].lower().strip()


def email_domain_risk_score(domain: str) -> float:
    """
    Return a risk score [0, 1] for an email domain.
    0 = safe known domain; 1 = highly suspicious / disposable.
    """
    if not isinstance(domain, str):
        return 0.5
    domain = domain.lower()
    if domain in cfg.SUSPICIOUS_EMAIL_DOMAINS:
        return 1.0
    if domain in cfg.EMAIL_DOMAINS_LEGIT:
        return 0.0
    # Unknown domain: moderate risk
    parts = domain.split(".")
    if len(parts) == 2 and len(parts[0]) < 4:
        return 0.7    # Very short domain prefix — suspicious
    return 0.3


def _name_to_tokens(name: str) -> List[str]:
    if not isinstance(name, str):
        return []
    return re.sub(r"[^a-z0-9]", " ", name.lower()).split()


def name_email_alignment(name_col: pd.Series, email_col: pd.Series) -> pd.Series:
    """
    Compute alignment score [0, 1] between a person's name and email prefix.

    Real users often have their name (or initials) in their email.
    AI-generated profiles can exhibit suspiciously perfect alignment or
    completely random mismatches (Yachamaneni et al., 2023).
    """
    scores = []
    for name, email in zip(name_col, email_col):
        name_tokens = set(_name_to_tokens(name))
        if not isinstance(email, str) or "@" not in email:
            scores.append(0.0)
            continue
        prefix = email.split("@")[0].lower()
        prefix_tokens = set(re.sub(r"[^a-z]", " ", prefix).split())
        if not name_tokens or not prefix_tokens:
            scores.append(0.5)
            continue
        overlap = len(name_tokens & prefix_tokens)
        score   = overlap / max(len(name_tokens), len(prefix_tokens))
        scores.append(score)
    return pd.Series(scores, index=name_col.index, name="name_email_alignment")




def build_ieee_demographic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer demographic coherence features from the IEEE-CIS merged dataset.

    Column reference:
      P_emaildomain  — purchaser email domain
      R_emaildomain  — recipient email domain
      addr1, addr2   — billing zip-code prefix, country code
      card1–card6    — card number prefix, bank, type, etc.
      id_12          — identity check result
      id_15          — found/new/not found device
      id_28, id_29   — browser fingerprint consistency
      id_30          — OS
      id_31          — browser
      DeviceType     — mobile / desktop
      DeviceInfo     — OS + browser string
    """
    feat = pd.DataFrame(index=df.index)

    # 1. Email domain risk scores
    if "P_emaildomain" in df.columns:
        p_domain = df["P_emaildomain"].apply(_email_domain)
        feat["p_email_domain_risk"] = p_domain.apply(email_domain_risk_score)
        feat["p_email_is_free"]     = p_domain.isin(cfg.EMAIL_DOMAINS_LEGIT).astype(int)
        feat["p_email_is_suspicious"] = p_domain.isin(cfg.SUSPICIOUS_EMAIL_DOMAINS).astype(int)

    if "R_emaildomain" in df.columns:
        r_domain = df["R_emaildomain"].apply(_email_domain)
        feat["r_email_domain_risk"] = r_domain.apply(email_domain_risk_score)

    # 2. Purchaser vs Recipient email domain mismatch
    if "P_emaildomain" in df.columns and "R_emaildomain" in df.columns:
        feat["email_domain_mismatch"] = (
            df["P_emaildomain"].fillna("") != df["R_emaildomain"].fillna("")
        ).astype(int)

    # 3. Address geographic plausibility
    if "addr1" in df.columns and "addr2" in df.columns:
        # addr2 is a country code — flag non-US (unusual for US-originated dataset)
        feat["addr_country_foreign"] = (df["addr2"].fillna(87) != 87).astype(int)
        feat["addr1_missing"]        = df["addr1"].isnull().astype(int)

    # 4. Identity verification flags (id_12 = matched identity; id_15 = device age)
    if "id_12" in df.columns:
        feat["identity_matched"] = (df["id_12"] == "Found").astype(int)
    if "id_15" in df.columns:
        feat["device_known"]     = (df["id_15"] == "Found").astype(int)

    # 5. Device fingerprint coherence (presence only; full device features handled by device.py)
    if "DeviceType" in df.columns:
        feat["is_mobile_device"] = (df["DeviceType"] == "mobile").astype(int)
    # Note: device_info_missing is created in src/features/device.py to avoid duplicate columns

    # 6. Card coherence — mismatch between card type and product code
    if "card4" in df.columns and "card6" in df.columns:
        # A 'credit' card with product code 'C' (cash advance) is higher risk
        is_credit = (df["card6"] == "credit")
        has_product_C = (df["ProductCD"] == "C") if "ProductCD" in df.columns else False
        feat["credit_cash_advance_flag"] = (is_credit & has_product_C).astype(int)

    # 7. Dist anomaly — distance between billing address and transaction location
    if "dist1" in df.columns:
        feat["dist1_log"]     = np.log1p(df["dist1"].fillna(0))
        feat["dist1_missing"] = df["dist1"].isnull().astype(int)

    logger.debug("IEEE demographic features: %d columns built", feat.shape[1])
    return feat




def build_lendingclub_demographic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer demographic coherence features from LendingClub data.

    Key identity-coherence signals:
      - Annual income vs loan amount ratio plausibility
      - Employment length vs credit history age
      - FICO range width (suspicious if very narrow or very wide)
    """
    feat = pd.DataFrame(index=df.index)

    # 1. Debt-to-income ratio from stated values
    if "dti" in df.columns:
        feat["dti"]         = df["dti"].fillna(df["dti"].median())
        feat["dti_extreme"] = (df["dti"] > 40).astype(int)   # >40% is high-risk

    # 2. Income vs loan amount ratio
    if "annual_inc" in df.columns and "loan_amnt" in df.columns:
        inc  = df["annual_inc"].replace(0, np.nan).fillna(1)
        feat["loan_to_income_ratio"] = df["loan_amnt"] / inc
        feat["income_log"]           = np.log1p(df["annual_inc"].fillna(0))

    # 3. FICO range width — synthetic profiles sometimes have unnaturally tight ranges
    if "fico_range_high" in df.columns and "fico_range_low" in df.columns:
        feat["fico_range_width"]    = df["fico_range_high"] - df["fico_range_low"]
        feat["fico_score_mid"]      = (df["fico_range_high"] + df["fico_range_low"]) / 2
        feat["fico_width_suspicious"] = (feat["fico_range_width"] < 5).astype(int)

    # 4. Employment length parsing
    if "emp_length" in df.columns:
        def parse_emp_len(v):
            if not isinstance(v, str):
                return np.nan
            v = v.lower()
            if "10+" in v:
                return 10.0
            if "< 1" in v:
                return 0.5
            m = re.search(r"(\d+)", v)
            return float(m.group(1)) if m else np.nan
        feat["emp_length_years"]   = df["emp_length"].apply(parse_emp_len)
        feat["emp_length_missing"] = feat["emp_length_years"].isnull().astype(int)
        feat["emp_length_years"]   = feat["emp_length_years"].fillna(0)

    # 5. Delinquency history
    if "delinq_2yrs" in df.columns:
        feat["has_delinquency"] = (df["delinq_2yrs"] > 0).astype(int)

    # 6. Revolving utilisation
    if "revol_util" in df.columns:
        util_str = df["revol_util"].astype(str).str.replace("%", "", regex=False)
        feat["revol_util_pct"] = pd.to_numeric(util_str, errors="coerce").fillna(50)

    # 7. Inquiry velocity (recent credit applications — high = bust-out risk)
    if "inq_last_6mths" in df.columns:
        feat["inq_6m"]         = df["inq_last_6mths"].fillna(0)
        feat["inq_6m_high"]    = (feat["inq_6m"] > 4).astype(int)

    logger.debug("LendingClub demographic features: %d columns", feat.shape[1])
    return feat




def build_uci_demographic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer demographic coherence features from UCI Credit Card data.
    Note: EDUCATION and SEX are available but flagged as protected proxies —
    they appear in the feature set only with explicit proxy-compliance logging.
    """
    feat = pd.DataFrame(index=df.index)

    if "LIMIT_BAL" in df.columns:
        feat["credit_limit_log"] = np.log1p(df["LIMIT_BAL"].fillna(0))

    if "AGE" in df.columns:
        feat["age_raw"]          = df["AGE"].fillna(df["AGE"].median())
        feat["age_plausible"]    = df["AGE"].between(18, 100).astype(int)

    # Payment status delta (sudden changes indicate bust-out)
    pay_cols = [c for c in df.columns if re.match(r"PAY_\d", c)]
    if len(pay_cols) >= 2:
        pay_df = df[pay_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        feat["pay_status_mean"]  = pay_df.mean(axis=1)
        feat["pay_status_std"]   = pay_df.std(axis=1)
        feat["pay_status_max"]   = pay_df.max(axis=1)
        feat["pay_status_delta"] = pay_df.iloc[:, 0] - pay_df.iloc[:, -1]

    # Bill amount trend
    bill_cols = [c for c in df.columns if c.startswith("BILL_AMT")]
    if len(bill_cols) >= 2:
        bill_df = df[bill_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        feat["bill_mean"]  = bill_df.mean(axis=1)
        feat["bill_std"]   = bill_df.std(axis=1)
        feat["bill_trend"] = bill_df.iloc[:, 0] - bill_df.iloc[:, -1]

    logger.debug("UCI demographic features: %d columns", feat.shape[1])
    return feat




def build_demographic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Route to the correct feature builder based on dataset_source column.
    Concatenates built features with original DataFrame.
    """
    source = df["dataset_source"].iloc[0] if "dataset_source" in df.columns else "ieee_cis"

    if "ieee" in source:
        feat = build_ieee_demographic_features(df)
    elif "lending" in source:
        feat = build_lendingclub_demographic_features(df)
    elif "uci" in source:
        feat = build_uci_demographic_features(df)
    else:
        logger.warning("Unknown dataset source '%s'; returning empty features", source)
        feat = pd.DataFrame(index=df.index)

    return pd.concat([df, feat], axis=1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    # Quick smoke-test with dummy data
    dummy = pd.DataFrame({
        "P_emaildomain": ["gmail.com", "mailinator.com", None],
        "R_emaildomain": ["gmail.com", "yahoo.com", "hotmail.com"],
        "addr1": [299.0, None, 325.0],
        "addr2": [87.0, 87.0, 60.0],
        "id_12": ["Found", None, "NotFound"],
        "id_15": ["Found", "New", None],
        "DeviceType": ["desktop", "mobile", None],
        "DeviceInfo": ["Windows", None, "iOS Device"],
        "dist1": [0.0, 150.0, None],
        "card4": ["visa", "mastercard", "visa"],
        "card6": ["debit", "credit", "credit"],
        "ProductCD": ["W", "C", "H"],
        "is_fraud": [0, 1, 0],
        "dataset_source": ["ieee_cis", "ieee_cis", "ieee_cis"],
    })
    result = build_demographic_features(dummy)
    print(result.T)
    print("\nDemographic feature module OK.")
