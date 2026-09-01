import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)


def train_isolation_forest(
    X_train: pd.DataFrame,
    y_train: Optional[pd.Series] = None,   # Not used by IF, but kept for API consistency
    contamination: float | str   = cfg.IF_CONTAMINATION,
    random_state: int            = cfg.RANDOM_STATE,
    save: bool = True,
) -> Tuple[object, Dict]:
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, f1_score

    # Estimate contamination from training labels if available
    if contamination == "auto" and y_train is not None:
        contamination = float(y_train.mean())
        logger.info("IF contamination estimated from labels: %.4f", contamination)

    logger.info("Training Isolation Forest (contamination=%.4f)...", contamination)
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_train.fillna(0))

    metrics = {}
    if y_train is not None:
        # decision_function: higher = more normal; invert to get anomaly score
        raw_scores  = -iso.decision_function(X_train.fillna(0))
        predictions = (iso.predict(X_train.fillna(0)) == -1).astype(int)

        # Normalise anomaly scores to [0, 1]
        s_min, s_max = raw_scores.min(), raw_scores.max()
        norm_scores = (raw_scores - s_min) / max(s_max - s_min, 1e-9)

        metrics = {
            "model":  "IsolationForest",
            "aucpr":  round(average_precision_score(y_train, norm_scores), 4),
            "f1":     round(f1_score(y_train, predictions, zero_division=0), 4),
        }
        logger.info("IF training metrics: %s", metrics)

    if save:
        path = cfg.MODELS_DIR / "level2_iso.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(iso, f)
        logger.info("Saved IsolationForest to %s", path)

    return iso, metrics


def score_isolation_forest(
    model,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    Return normalised anomaly scores [0, 1] for Isolation Forest.
    1 = highly anomalous (likely synthetic); 0 = normal.
    """
    raw    = -model.decision_function(X.fillna(0))
    s_min  = raw.min()
    s_max  = raw.max()
    normed = (raw - s_min) / max(s_max - s_min, 1e-9)
    return normed


class FraudAutoencoder:

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list   = cfg.AUTOENCODER_HIDDEN,
        lr: float           = cfg.AUTOENCODER_LR,
        epochs: int         = cfg.AUTOENCODER_EPOCHS,
        batch_size: int     = cfg.AUTOENCODER_BATCH,
        random_state: int   = cfg.RANDOM_STATE,
    ):
        import torch
        import torch.nn as nn

        self.input_dim  = input_dim
        self.epochs     = epochs
        self.batch_size = batch_size
        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(random_state)
        # Explicit RNG for batch shuffling — avoids depending on the global NumPy
        # RNG state, which varies based on what else has run before this call.
        self._rng = np.random.default_rng(random_state)

        # Build encoder layers
        encoder_layers = []
        prev = input_dim
        for h in hidden_dims[: len(hidden_dims) // 2 + 1]:
            encoder_layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)]
            prev = h
        self.encoder = nn.Sequential(*encoder_layers).to(self.device)

        # Build decoder layers (mirror of encoder)
        decoder_layers = []
        for h in hidden_dims[len(hidden_dims) // 2 + 1 :]:
            decoder_layers += [nn.Linear(prev, h), nn.ReLU(), nn.BatchNorm1d(h)]
            prev = h
        decoder_layers += [nn.Linear(prev, input_dim)]   # Final reconstruction
        self.decoder = nn.Sequential(*decoder_layers).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=lr,
        )
        self.criterion = nn.MSELoss()
        self.threshold_  = None   # Set after fit
        self._scaler     = None   # StandardScaler fitted on legitimate data

    def fit(self, X_legit: np.ndarray) -> "FraudAutoencoder":
        """Train on legitimate-only data."""
        import torch
        from sklearn.preprocessing import StandardScaler

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_legit).astype(np.float32)

        logger.info("Training Autoencoder on %d legitimate samples (%d epochs)...",
                    len(X_scaled), self.epochs)

        n = len(X_scaled)
        for epoch in range(self.epochs):
            self.encoder.train()
            self.decoder.train()
            # Use the instance-level seeded RNG, not global np.random, so
            # shuffle order is reproducible regardless of upstream RNG state.
            idx      = self._rng.permutation(n)
            ep_loss  = 0.0
            n_batches = 0
            for i in range(0, n, self.batch_size):
                batch = torch.FloatTensor(X_scaled[idx[i: i + self.batch_size]]).to(self.device)
                recon = self.decoder(self.encoder(batch))
                loss  = self.criterion(recon, batch)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                ep_loss  += loss.item()
                n_batches += 1

            if (epoch + 1) % 10 == 0:
                logger.debug("Autoencoder epoch %d/%d | loss=%.6f",
                             epoch + 1, self.epochs, ep_loss / max(n_batches, 1))

        # Set threshold: 95th percentile of reconstruction error on training (legit) data
        errors = self._reconstruction_error(X_scaled)
        self.threshold_ = float(np.percentile(errors,
                                               cfg.RECONSTRUCTION_PERCENTILE))
        logger.info("Autoencoder threshold set to %.6f (p%d of legit errors)",
                    self.threshold_, cfg.RECONSTRUCTION_PERCENTILE)
        return self

    def _reconstruction_error(self, X_scaled: np.ndarray) -> np.ndarray:
        """Compute per-sample MSE reconstruction error."""
        import torch
        self.encoder.eval()
        self.decoder.eval()
        errors = []
        with torch.no_grad():
            for i in range(0, len(X_scaled), self.batch_size):
                batch = torch.FloatTensor(X_scaled[i: i + self.batch_size]).to(self.device)
                recon = self.decoder(self.encoder(batch))
                mse   = ((batch - recon) ** 2).mean(dim=1).cpu().numpy()
                errors.extend(mse)
        return np.array(errors)

    def score(self, X: np.ndarray) -> np.ndarray:
        """
        Return normalised anomaly scores [0, 1].
        Score = reconstruction_error / threshold (clipped to 1).
        Score > 1 indicates anomaly.
        """
        X_scaled = self._scaler.transform(X).astype(np.float32)
        errors   = self._reconstruction_error(X_scaled)
        return np.clip(errors / max(self.threshold_, 1e-9), 0, 5) / 5.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Binary prediction: 1 = anomaly (possible synthetic), 0 = normal."""
        X_scaled = self._scaler.transform(X).astype(np.float32)
        errors   = self._reconstruction_error(X_scaled)
        return (errors > self.threshold_).astype(int)

    def save(self, path: Path) -> None:
        import torch
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "scaler":  self._scaler,
            "threshold": self.threshold_,
            "input_dim": self.input_dim,
        }, path)
        logger.info("Saved Autoencoder to %s", path)

    @classmethod
    def load(cls, path: Path, input_dim: int) -> "FraudAutoencoder":
        import torch
        ae = cls(input_dim=input_dim)
        # weights_only=False required: checkpoint embeds a sklearn StandardScaler
        # alongside the model state_dicts (saved as a single dict by torch.save).
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        ae.encoder.load_state_dict(checkpoint["encoder"])
        ae.decoder.load_state_dict(checkpoint["decoder"])
        ae._scaler    = checkpoint["scaler"]
        ae.threshold_ = checkpoint["threshold"]
        logger.info("Loaded Autoencoder from %s (threshold=%.6f)", path, ae.threshold_)
        return ae


def train_autoencoder(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series]   = None,
    save: bool = True,
) -> Tuple[FraudAutoencoder, Dict]:
    """
    Train the autoencoder exclusively on legitimate (is_fraud=0) training data.
    Evaluate reconstruction error distribution on validation set as anomaly metric.
    """
    from evaluation.metrics import evaluate_model

    X_legit = X_train[y_train == 0].fillna(0).values.astype(np.float32)
    logger.info("Training autoencoder on %d legitimate samples...", len(X_legit))

    ae = FraudAutoencoder(input_dim=X_legit.shape[1])
    ae.fit(X_legit)

    metrics = {}
    if X_val is not None and y_val is not None:
        X_val_np = X_val.fillna(0).values.astype(np.float32)
        y_prob   = ae.score(X_val_np)
        y_pred   = ae.predict(X_val_np)
        metrics  = evaluate_model(y_val, y_pred, y_prob, model_name="Autoencoder")

    if save:
        ae.save(cfg.MODELS_DIR / "level2_autoencoder.pt")

    return ae, metrics


def compute_anomaly_score(
    iso_model,
    ae_model: FraudAutoencoder,
    X: pd.DataFrame,
    w_iso: float = 0.5,
    w_ae:  float = 0.5,
) -> np.ndarray:
    """
    Combine Isolation Forest and Autoencoder scores into a single anomaly score.
    Weights are equal by default; calibrated by SIRS optimisation.
    """
    iso_scores = score_isolation_forest(iso_model, X)
    ae_scores  = ae_model.score(X.fillna(0).values.astype(np.float32))
    combined   = w_iso * iso_scores + w_ae * ae_scores
    return combined.clip(0, 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    n = 2000
    X = pd.DataFrame(np.random.randn(n, 20), columns=[f"f{i}" for i in range(20)])
    y = pd.Series(np.random.choice([0, 1], size=n, p=[0.97, 0.03]), name="is_fraud")

    iso, iso_metrics = train_isolation_forest(X, y, save=False)
    print("IF metrics:", iso_metrics)
    print("IF scores (first 5):", score_isolation_forest(iso, X[:5]))

    ae, ae_metrics = train_autoencoder(X, y, X.tail(200), y.tail(200), save=False)
    print("AE metrics:", ae_metrics)
    print("AE scores (first 5):", ae.score(X[:5].fillna(0).values.astype(np.float32)))

    combined = compute_anomaly_score(iso, ae, X[:5])
    print("Combined anomaly score:", combined)
    print("\nLevel 2 anomaly module OK.")
