import hashlib
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)


def _parse_os(device_info: str) -> str:
    """Extract OS family from DeviceInfo string."""
    if not isinstance(device_info, str):
        return "unknown"
    di = device_info.lower()
    if "windows" in di:
        return "windows"
    if "mac" in di or "ios" in di or "iphone" in di or "ipad" in di:
        return "apple"
    if "android" in di or "samsung" in di or "huawei" in di:
        return "android"
    if "linux" in di:
        return "linux"
    return "other"


def _parse_browser(device_info: str) -> str:
    """Extract browser family from DeviceInfo string."""
    if not isinstance(device_info, str):
        return "unknown"
    di = device_info.lower()
    if "chrome" in di:
        return "chrome"
    if "firefox" in di:
        return "firefox"
    if "safari" in di:
        return "safari"
    if "edge" in di:
        return "edge"
    if "ie" in di or "trident" in di:
        return "ie"
    return "other"


def _fingerprint_hash(row: pd.Series, cols: list) -> str:
    """Create a deterministic hash of a set of columns — used as device fingerprint."""
    parts = [str(row.get(c, "")) for c in cols]
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]




# IEEE-CIS identity column semantics (partially documented by competition host)
_ID_SEMANTICS = {
    "id_01": "security_response_01",    # Scaled security metric
    "id_02": "security_response_02",
    "id_05": "app_count_linked_accounts",
    "id_06": "app_count_devices",
    "id_09": "addr_change_flag",        # Whether billing addr changed
    "id_10": "addr_change_count",
    "id_11": "days_since_card_issued",  # Proxy for account/card age
    "id_12": "is_proxy_or_vpn",         # Found/NotFound/New
    "id_13": "linked_device_count",
    "id_14": "timezone_offset",         # Time zone offset from billing address
    "id_15": "device_found_in_db",      # Found/NotFound/New
    "id_16": "linked_phones",
    "id_17": "device_count_linked",
    "id_19": "browser_screen_height",
    "id_20": "browser_screen_width",
    "id_28": "is_device_found",         # Found/NotFound
    "id_29": "browser_language",
    "id_30": "os_version",
    "id_31": "browser_agent",
    "id_32": "screen_resolution",
    "id_33": "device_timezone",
    "id_34": "found_match_count",
    "id_35": "is_android",              # T/F
    "id_36": "is_mobile",
    "id_37": "is_samsung",
    "id_38": "is_safari",
}


def build_ieee_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build device and network footprint features from IEEE-CIS identity data.

    Returns a DataFrame of engineered features aligned to df.index.
    """
    feat = pd.DataFrame(index=df.index)

    # ── 1. Device type classification ──
    if "DeviceType" in df.columns:
        feat["device_is_mobile"]  = (df["DeviceType"] == "mobile").astype(int)
        feat["device_is_desktop"] = (df["DeviceType"] == "desktop").astype(int)
        feat["device_type_missing"] = df["DeviceType"].isnull().astype(int)

    # ── 2. OS and browser extraction ──
    if "DeviceInfo" in df.columns:
        feat["device_os"]      = df["DeviceInfo"].apply(_parse_os).astype("category")
        feat["device_browser"] = df["DeviceInfo"].apply(_parse_browser).astype("category")
        feat["device_info_missing"] = df["DeviceInfo"].isnull().astype(int)

        # One-hot encode OS
        os_dummies = pd.get_dummies(feat["device_os"], prefix="os", dtype=int)
        feat = pd.concat([feat.drop(columns=["device_os"]), os_dummies], axis=1)

        browser_dummies = pd.get_dummies(feat["device_browser"], prefix="browser", dtype=int)
        feat = pd.concat([feat.drop(columns=["device_browser"]), browser_dummies], axis=1)

    # ── 3. Device fingerprint coherence ──
    fp_cols = ["DeviceType", "DeviceInfo", "id_30", "id_31", "id_32"]
    fp_cols_present = [c for c in fp_cols if c in df.columns]
    if fp_cols_present:
        feat["device_fingerprint"] = df.apply(
            lambda r: _fingerprint_hash(r, fp_cols_present), axis=1
        )
        # Count how many other transactions share this fingerprint in the dataset
        fp_counts = feat["device_fingerprint"].map(
            feat["device_fingerprint"].value_counts()
        )
        feat["device_fp_frequency"]  = fp_counts
        feat["device_fp_shared"]     = (fp_counts > 1).astype(int)
        feat["device_fp_high_share"] = (fp_counts > 10).astype(int)

    # ── 4. Card age proxy (id_11 = days since card was issued) ──
    if "id_11" in df.columns:
        card_age = pd.to_numeric(df["id_11"], errors="coerce")
        feat["card_age_days"]    = card_age.fillna(-1)
        feat["card_age_missing"] = card_age.isnull().astype(int)
        feat["card_is_new"]      = (card_age < 30).astype(int)   # <30 days old → new card

    # ── 5. Address change flags ──
    if "id_09" in df.columns:
        feat["addr_changed"]    = pd.to_numeric(df["id_09"], errors="coerce").fillna(0)
    if "id_10" in df.columns:
        feat["addr_change_cnt"] = pd.to_numeric(df["id_10"], errors="coerce").fillna(0)

    # ── 6. Linked account / device counts ──
    for src_col, dest_col in [("id_05", "linked_acct_cnt"),
                               ("id_06", "linked_device_cnt"),
                               ("id_13", "linked_device2_cnt"),
                               ("id_17", "linked_device3_cnt")]:
        if src_col in df.columns:
            feat[dest_col] = pd.to_numeric(df[src_col], errors="coerce").fillna(0)

    # Total linked signals — high count = ring member
    link_cols = [c for c in ["linked_acct_cnt", "linked_device_cnt",
                               "linked_device2_cnt", "linked_device3_cnt"]
                 if c in feat.columns]
    if link_cols:
        feat["total_linked_signals"] = feat[link_cols].sum(axis=1)
        feat["high_link_flag"]       = (feat["total_linked_signals"] > 5).astype(int)

    # ── 7. Browser security flags ──
    if "id_35" in df.columns:   # is_android (T/F)
        feat["is_android"] = (df["id_35"] == "T").astype(int)
    if "id_38" in df.columns:   # is_safari
        feat["is_safari"]  = (df["id_38"] == "T").astype(int)

    # ── 8. Screen resolution coherence ──
    # id_19 = height, id_20 = width — unusually common resolutions can indicate automation
    if "id_19" in df.columns and "id_20" in df.columns:
        h = pd.to_numeric(df["id_19"], errors="coerce").fillna(0)
        w = pd.to_numeric(df["id_20"], errors="coerce").fillna(0)
        feat["screen_area"]           = h * w
        feat["screen_aspect_ratio"]   = w / h.replace(0, 1)
        # Common bot resolution: 1920×1080
        feat["screen_is_bot_common"]  = ((h == 1080) & (w == 1920)).astype(int)

    # ── 9. Timezone mismatch ──
    # id_14 = timezone offset; large offsets vs billing address suggest VPN/proxy
    if "id_14" in df.columns:
        tz = pd.to_numeric(df["id_14"], errors="coerce").fillna(0)
        feat["timezone_offset"]        = tz
        feat["timezone_extreme"]       = (tz.abs() > 480).astype(int)  # >8hr offset

    # ── 10. Missing identity data count (many missing = thin file = synthetic risk) ──
    id_cols = [c for c in df.columns if re.match(r"^id_\d+$", c)]
    if id_cols:
        feat["identity_missing_count"] = df[id_cols].isnull().sum(axis=1)
        feat["identity_thin_file"]     = (feat["identity_missing_count"] >
                                          len(id_cols) * 0.5).astype(int)

    logger.debug("IEEE device features: %d columns built", feat.shape[1])
    return feat




def compute_shared_device_score(
    df: pd.DataFrame,
    edge_cols: list = cfg.GRAPH_EDGE_COLS,
) -> pd.Series:
    """
    Compute a scalar 'shared device risk' score per record based on how many
    other applications share the same device / card / email-domain identifiers.

    This is a simplified (non-graph) version of the relational signal computed
    by the GAT in Level 3. It provides an early signal for Level 2 models.

    Returns a Series with values in [0, ∞) — log-normalised for use as a feature.
    """
    scores = pd.Series(0.0, index=df.index)
    present_cols = [c for c in edge_cols if c in df.columns]

    if not present_cols:
        return scores

    for col in present_cols:
        col_values  = df[col].fillna("__MISSING__")
        value_counts = col_values.map(col_values.value_counts())
        # Log1p normalised count of other records sharing this value
        scores += np.log1p(value_counts - 1)   # -1 to exclude self

    return np.log1p(scores).rename("shared_device_score")




def build_device_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build device / network features and attach shared-device score.
    Only IEEE-CIS has rich device data; UCI and LendingClub get minimal features.
    """
    source = df["dataset_source"].iloc[0] if "dataset_source" in df.columns else "ieee_cis"

    if "ieee" in source or "synthetic" in source:
        feat = build_ieee_device_features(df)
    else:
        # For UCI and LendingClub: minimal placeholder features
        feat = pd.DataFrame(index=df.index)
        feat["device_info_missing"]    = 1
        feat["identity_missing_count"] = 0

    # Shared device score applies to any dataset
    shared_score = compute_shared_device_score(df)
    feat["shared_device_score"] = shared_score.values

    return pd.concat([df, feat], axis=1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    np.random.seed(42)
    n = 50
    dummy = pd.DataFrame({
        "DeviceType":    ["desktop", "mobile", None] * (n // 3) + ["desktop"] * (n % 3),
        "DeviceInfo":    ["Windows Chrome/90", "iOS Safari", "Android Chrome"] * (n // 3)
                         + ["Windows"] * (n % 3),
        "id_11": np.random.choice([5.0, 14.0, 30.0, None, 200.0], n),
        "id_19": np.random.choice([768.0, 1080.0, 900.0], n),
        "id_20": np.random.choice([1366.0, 1920.0, 1440.0], n),
        "card1": np.random.randint(1000, 9999, n),
        "addr1": np.random.randint(100, 999, n),
        "P_emaildomain": np.random.choice(["gmail.com", "yahoo.com", "tempmail.com"], n),
        "is_fraud": np.zeros(n, int),
        "dataset_source": ["ieee_cis"] * n,
    })
    result = build_device_features(dummy)
    print(result[["device_is_mobile", "device_fp_frequency", "identity_missing_count",
                   "shared_device_score"]].head(10))
    print("\nDevice feature module OK.")
