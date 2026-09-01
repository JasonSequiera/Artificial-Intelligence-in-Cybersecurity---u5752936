"""
src/models/sirs.py — Synthetic Identity Risk Score (SIRS) composite scorer.

The SIRS is the primary novel contribution of this dissertation (lit review §12 Gap 6).
It synthesises outputs from all three model tiers into a single interpretable,
analyst-facing metric with four risk tiers: LOW / MEDIUM / HIGH / CRITICAL.

Architecture:
  SIRS = Σ wᵢ · Scoreᵢ   (weighted sum, Bayesian-calibrated)

Components:
  1. ensemble_score   — max of XGBoost and LightGBM fraud probabilities
  2. anomaly_score    — combined Isolation Forest + Autoencoder reconstruction error
  3. coherence_score  — demographic coherence assessment (from src/features/demographic.py)
  4. smoothness_score — manufactured normality signal (from src/features/behavioural.py)

Calibration:
  Weights are initialised from config.SIRS_WEIGHTS and optionally calibrated
  via Bayesian optimisation (Optuna) on a validation set with known labels.

Explainability:
  Per-record SIRS decomposition shows which component drove the score,
  enabling the regulator-friendly audit trail required by FCA Consumer Duty.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)


class SIRSScorer:
    """
    Synthetic Identity Risk Score composer.

    Usage:
        scorer = SIRSScorer()
        sirs_df = scorer.score(
            ensemble_scores  = xgb_probs,
            anomaly_scores   = combined_anomaly,
            coherence_scores = coherence_series,
            smoothness_scores = smoothness_series,
        )
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or dict(cfg.SIRS_WEIGHTS)
        self._normalise_weights()
        self.calibrated_ = False
        logger.info("SIRS initialised with weights: %s", self.weights)

    def _normalise_weights(self) -> None:
        total = sum(self.weights.values())
        if total > 0:
            self.weights = {k: v / total for k, v in self.weights.items()}

    def score(
        self,
        ensemble_scores:   np.ndarray,
        anomaly_scores:    np.ndarray,
        coherence_scores:  Optional[np.ndarray] = None,
        smoothness_scores: Optional[np.ndarray] = None,
        n: Optional[int]   = None,
    ) -> pd.DataFrame:
        """
        Compute SIRS for each record.

        All score arrays must be in [0, 1] with 1 = highest fraud risk.
        Returns a DataFrame with individual component scores and the composite SIRS.
        """
        if n is None:
            n = len(ensemble_scores)

        # Build score matrix
        components = {
            "ensemble_score":   np.clip(np.asarray(ensemble_scores, dtype=float), 0, 1),
            "anomaly_score":    np.clip(np.asarray(anomaly_scores, dtype=float), 0, 1),
            "coherence_score":  np.clip(np.asarray(coherence_scores) if coherence_scores is not None
                                        else np.zeros(n), 0, 1),
            "smoothness_score": np.clip(np.asarray(smoothness_scores) if smoothness_scores is not None
                                        else np.zeros(n), 0, 1),
        }

        # Weighted sum
        sirs = np.zeros(n)
        for key, arr in components.items():
            w = self.weights.get(key, 0.0)
            sirs += w * arr

        sirs = np.clip(sirs, 0, 1)

        # Risk tier assignment via np.select (robust against boundary edge-cases)
        tiers = np.select(
            condlist=[
                sirs >= cfg.SIRS_THRESHOLDS["CRITICAL"],
                sirs >= cfg.SIRS_THRESHOLDS["HIGH"],
                sirs >= cfg.SIRS_THRESHOLDS["MEDIUM"],
                sirs >= cfg.SIRS_THRESHOLDS["LOW"],
            ],
            choicelist=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
            default="MINIMAL",
        )

        result = pd.DataFrame(components)
        result["sirs"]      = sirs
        result["risk_tier"] = tiers
        result["weights"]   = str(self.weights)

        return result

    def calibrate(
        self,
        ensemble_scores:    np.ndarray,
        anomaly_scores:     np.ndarray,
        coherence_scores:   Optional[np.ndarray],
        smoothness_scores:  Optional[np.ndarray],
        y_true:             np.ndarray,
        n_trials: int       = 100,
    ) -> Dict[str, float]:
        """
        Bayesian calibration of SIRS weights via Optuna to maximise AUC-PR.

        After calibration, self.weights is updated and self.calibrated_ = True.
        """
        import optuna
        from sklearn.metrics import average_precision_score

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        n = len(y_true)

        def objective(trial):
            w = {
                "ensemble_score":   trial.suggest_float("ensemble",   0.0, 1.0),
                "anomaly_score":    trial.suggest_float("anomaly",    0.0, 1.0),
                "coherence_score":  trial.suggest_float("coherence",  0.0, 1.0),
                "smoothness_score": trial.suggest_float("smoothness", 0.0, 1.0),
            }
            total = sum(w.values())
            if total < 1e-9:
                return 0.0
            w = {k: v / total for k, v in w.items()}

            sirs_scores = (
                w["ensemble_score"]   * np.clip(ensemble_scores, 0, 1) +
                w["anomaly_score"]    * np.clip(anomaly_scores, 0, 1) +
                w["coherence_score"]  * (np.clip(coherence_scores, 0, 1) if coherence_scores is not None else np.zeros(n)) +
                w["smoothness_score"] * (np.clip(smoothness_scores, 0, 1) if smoothness_scores is not None else np.zeros(n))
            )
            return average_precision_score(y_true, sirs_scores)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=cfg.RANDOM_STATE),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        best = study.best_params
        total = sum(best.values())
        self.weights = {
            "ensemble_score":   best["ensemble"]   / total,
            "anomaly_score":    best["anomaly"]    / total,
            "coherence_score":  best["coherence"]  / total,
            "smoothness_score": best["smoothness"] / total,
        }
        self.calibrated_ = True
        logger.info("SIRS calibrated. Best AUC-PR=%.4f | Weights=%s",
                    study.best_value, self.weights)
        return self.weights

    def explain_record(
        self,
        sirs_row: pd.Series,
        shap_values: Optional[Dict] = None,
    ) -> str:
        """
        Generate a human-readable explanation for one flagged record.
        Suitable for the FCA Consumer Duty audit trail.
        """
        lines = [
            f"╔══════ SIRS DECISION REPORT ══════╗",
            f"║ SIRS Score : {sirs_row['sirs']:.4f}",
            f"║ Risk Tier  : {sirs_row['risk_tier']}",
            f"╠══════════════════════════════════╣",
        ]
        component_map = {
            "ensemble_score":   "Supervised Ensemble (XGB/LGB)",
            "anomaly_score":    "Anomaly Detection (ISO+AE)",
            "coherence_score":  "Demographic Coherence",
            "smoothness_score": "Behavioural Smoothness",
        }
        for key, label in component_map.items():
            if key in sirs_row:
                w = self.weights.get(key, 0.0)
                contribution = w * sirs_row[key]
                lines.append(
                    f"║ {label:<32} : {sirs_row[key]:.3f} "
                    f"(weight={w:.2f}, contrib={contribution:.3f})"
                )
        lines.append("╚══════════════════════════════════╝")

        if shap_values:
            lines.append("\nTop SHAP feature contributions:")
            for feat, val in sorted(shap_values.items(),
                                     key=lambda x: abs(x[1]), reverse=True)[:5]:
                lines.append(f"  {feat:<40} : {val:+.4f}")

        return "\n".join(lines)


def sirs_dashboard_summary(sirs_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate SIRS results into a risk-tier summary table for reporting."""
    summary = sirs_df.groupby("risk_tier").agg(
        count          = ("sirs", "count"),
        mean_sirs      = ("sirs", "mean"),
        max_sirs       = ("sirs", "max"),
        mean_ensemble  = ("ensemble_score", "mean"),
        mean_anomaly   = ("anomaly_score", "mean"),
        mean_coherence = ("coherence_score", "mean"),
        mean_smooth    = ("smoothness_score", "mean"),
    ).round(4)
    return summary


def sirs_threshold_sweep(
    sirs_scores: np.ndarray,
    y_true:      np.ndarray,
    thresholds:  Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Sweep SIRS decision thresholds and compute precision/recall/F1 at each.
    Useful for selecting the operating point for a given fraud budget.
    """
    from sklearn.metrics import precision_score, recall_score, f1_score

    if thresholds is None:
        thresholds = np.linspace(0.1, 0.95, 50)

    rows = []
    for t in thresholds:
        preds = (sirs_scores >= t).astype(int)
        tp    = ((preds == 1) & (y_true == 1)).sum()
        fp    = ((preds == 1) & (y_true == 0)).sum()
        fn    = ((preds == 0) & (y_true == 1)).sum()
        rows.append({
            "threshold": round(t, 3),
            "precision": round(precision_score(y_true, preds, zero_division=0), 4),
            "recall":    round(recall_score(y_true, preds, zero_division=0), 4),
            "f1":        round(f1_score(y_true, preds, zero_division=0), 4),
            "tp": tp, "fp": fp, "fn": fn,
            "flagged": preds.sum(),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    n = 1000

    scorer = SIRSScorer()
    result = scorer.score(
        ensemble_scores   = np.random.beta(2, 8, n),
        anomaly_scores    = np.random.beta(1, 9, n),
        coherence_scores  = np.random.beta(1, 9, n),
        smoothness_scores = np.random.beta(2, 8, n),
    )
    print(result.head(5))
    print("\nRisk tier distribution:")
    print(result["risk_tier"].value_counts())

    # Print a sample record explanation
    sample = result.iloc[0]
    print("\n" + scorer.explain_record(sample))

    summary = sirs_dashboard_summary(result)
    print("\nDashboard summary:")
    print(summary)

    print("\nSIRS module OK.")
