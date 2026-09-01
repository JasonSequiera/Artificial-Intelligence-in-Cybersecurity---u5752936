"""
src/imbalance/smote_strategy.py — SMOTE and Gaussian noise oversampling strategies.

Implements the three competing imbalance-handling strategies compared in the
dissertation's ablation study (lit review §7):

  1. Standard SMOTE            (Cheah et al., 2023; Isangediok & Gajamannage, 2022)
  2. GANified-SMOTE            (Charitou et al., 2021; Cheah et al., 2023)
  3. Cost-sensitive learning   (Velarde et al., 2023; Zhang et al., 2023)
  4. Gaussian noise injection  (Becerra-Suarez et al., 2025) — bonus comparator

The module returns (X_resampled, y_resampled) ready for model training,
except cost-sensitive which returns the original data plus class_weight.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg

logger = logging.getLogger(__name__)




def apply_smote(
    X: pd.DataFrame,
    y: pd.Series,
    k_neighbors: int = cfg.SMOTE_K_NEIGHBORS,
    random_state: int = cfg.RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE (Synthetic Minority Over-sampling Technique).

    Interpolates synthetic minority samples between existing minority-class
    nearest neighbours in feature space.
    """
    from imblearn.over_sampling import SMOTE

    logger.info("Applying SMOTE (k=%d, minority class count=%d)...",
                k_neighbors, y.sum())
    # n_jobs removed: modern imbalanced-learn parallelises internally
    smote = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    X_res, y_res = smote.fit_resample(X.fillna(0), y)
    logger.info("After SMOTE: %d rows (fraud rate: %.2f%%)",
                len(y_res), 100 * y_res.mean())
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)




class MinorityGAN:
 
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = cfg.GAN_LATENT_DIM,
        epochs: int = cfg.GAN_EPOCHS,
        lr: float = 1e-3,
        random_state: int = cfg.RANDOM_STATE,
        device: str = "cpu",
    ):
        import torch
        import torch.nn as nn

        self.input_dim    = input_dim
        self.latent_dim   = latent_dim
        self.epochs       = epochs
        self.lr           = lr
        self.device_str   = device
        self.device       = torch.device(device)

        torch.manual_seed(random_state)
        np.random.seed(random_state)

        # Generator: latent → feature space
        self.generator = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.LeakyReLU(0.2),
            nn.Linear(64, 128),        nn.LeakyReLU(0.2),
            nn.BatchNorm1d(128),
            nn.Linear(128, input_dim),
        ).to(self.device)

        # Discriminator: feature space → real/fake
        self.discriminator = nn.Sequential(
            nn.Linear(input_dim, 128), nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(128, 64),        nn.LeakyReLU(0.2),
            nn.Linear(64, 1),          nn.Sigmoid(),
        ).to(self.device)

        self.opt_G = torch.optim.Adam(self.generator.parameters(),     lr=lr, betas=(0.5, 0.999))
        self.opt_D = torch.optim.Adam(self.discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
        self.bce   = nn.BCELoss()

    def fit(self, X_minority: np.ndarray) -> None:
        """Train on minority-class samples only."""
        import torch

        X_tensor = torch.FloatTensor(X_minority).to(self.device)
        n         = len(X_minority)
        batch_sz  = min(64, n)

        logger.info("Training MinorityGAN on %d samples for %d epochs...",
                    n, self.epochs)
        for epoch in range(self.epochs):
            idx     = np.random.choice(n, batch_sz, replace=(n < batch_sz))
            real    = X_tensor[idx]
            bs      = real.shape[0]

            # — Discriminator step —
            z     = torch.randn(bs, self.latent_dim).to(self.device)
            fake  = self.generator(z).detach()
            d_real = self.discriminator(real)
            d_fake = self.discriminator(fake)
            loss_D = self.bce(d_real, torch.ones(bs, 1).to(self.device)) + \
                     self.bce(d_fake, torch.zeros(bs, 1).to(self.device))
            self.opt_D.zero_grad()
            loss_D.backward()
            self.opt_D.step()

            # — Generator step (feature-matching loss) —
            z     = torch.randn(bs, self.latent_dim).to(self.device)
            fake  = self.generator(z)
            # Feature-matching: match mean activations of discriminator's hidden layer
            fm_real  = real.mean(dim=0)
            fm_fake  = fake.mean(dim=0)
            loss_G   = ((fm_real.detach() - fm_fake) ** 2).mean()
            self.opt_G.zero_grad()
            loss_G.backward()
            self.opt_G.step()

            if (epoch + 1) % 25 == 0:
                logger.debug("GAN epoch %d/%d | D_loss=%.4f | G_loss=%.4f",
                             epoch + 1, self.epochs, loss_D.item(), loss_G.item())

    def generate(self, n: int) -> np.ndarray:
        """Generate n synthetic minority-class samples."""
        import torch
        self.generator.eval()
        with torch.no_grad():
            z    = torch.randn(n, self.latent_dim).to(self.device)
            fake = self.generator(z).cpu().numpy()
        return fake


def apply_ganified_smote(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = cfg.RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series]:
 
    from imblearn.over_sampling import SMOTE

    X_num = X.fillna(0).values.astype(np.float32)
    y_arr = y.values

    X_min  = X_num[y_arr == 1]
    n_maj  = (y_arr == 0).sum()
    n_min  = len(X_min)
    gap    = n_maj - n_min                # How many we need to generate

    if gap <= 0:
        logger.info("Classes already balanced — skipping GANified-SMOTE.")
        return X, y

    # Train GAN on minority class
    gan = MinorityGAN(input_dim=X_num.shape[1], random_state=random_state)
    gan.fit(X_min)

    # Generate half the gap via GAN
    n_gan   = gap // 2
    X_gan   = gan.generate(n_gan)
    y_gan   = np.ones(n_gan, dtype=int)

    # Combine real minority + GAN samples
    X_aug   = np.vstack([X_num, X_gan])
    y_aug   = np.concatenate([y_arr, y_gan])

    # Apply SMOTE on augmented dataset to fill remaining gap
    logger.info("Applying SMOTE on GAN-augmented data (gap remaining: %d)...", gap - n_gan)
    # n_jobs removed: modern imbalanced-learn parallelises internally
    smote = SMOTE(
        k_neighbors=min(cfg.SMOTE_K_NEIGHBORS, n_min + n_gan - 1),
        random_state=random_state,
    )
    X_res, y_res = smote.fit_resample(X_aug, y_aug)

    logger.info("After GANified-SMOTE: %d rows (fraud rate: %.2f%%)",
                len(y_res), 100 * y_res.mean())
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)




def compute_class_weight(y: pd.Series) -> float:
    """
    Compute the scale_pos_weight value for XGBoost (ratio of negatives to positives).
    Per Velarde et al. (2023): directly optimising class weights outperforms 50/50 resampling.
    """
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    if n_pos == 0:
        return 1.0
    weight = n_neg / n_pos
    logger.info("Cost-sensitive weight: %.2f (neg=%d, pos=%d)", weight, n_neg, n_pos)
    return float(weight)


def apply_cost_sensitive(
    X: pd.DataFrame,
    y: pd.Series,
) -> Tuple[pd.DataFrame, pd.Series, float]:
    """
    Return the original dataset unchanged plus the class weight scalar.
    Pass the returned weight to model constructors (scale_pos_weight for XGBoost,
    class_weight for sklearn models).
    """
    weight = compute_class_weight(y)
    logger.info("Using cost-sensitive strategy (no resampling). Weight = %.2f", weight)
    return X, y, weight




def apply_gaussian_noise(
    X: pd.DataFrame,
    y: pd.Series,
    sigma: float = cfg.GAUSSIAN_NOISE_STD,
    random_state: int = cfg.RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Inject Gaussian noise into existing minority-class samples to increase diversity.

    Per Becerra-Suarez et al. (2025): σ=0.01 achieves near-perfect performance
    while preserving distributional shape — lighter than SMOTE or GANs.
    """
    # Use explicit RNG to avoid NumPy FutureWarning about global state
    rng    = np.random.default_rng(random_state)
    X_num  = X.fillna(0).values.astype(np.float32)
    y_arr  = y.values

    X_min  = X_num[y_arr == 1]
    n_maj  = (y_arr == 0).sum()
    n_min  = len(X_min)
    gap    = n_maj - n_min

    if gap <= 0:
        return X, y

    # Sample with replacement from minority and add Gaussian noise
    idx    = rng.choice(n_min, size=gap, replace=True)
    noise  = rng.normal(0, sigma * np.abs(X_min[idx]) + 1e-8, X_min[idx].shape)
    X_new  = X_min[idx] + noise
    y_new  = np.ones(gap, dtype=int)

    X_res  = np.vstack([X_num, X_new])
    y_res  = np.concatenate([y_arr, y_new])

    logger.info("After Gaussian noise: %d rows (fraud rate: %.2f%%)",
                len(y_res), 100 * y_res.mean())
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)




def apply_imbalance_strategy(
    X: pd.DataFrame,
    y: pd.Series,
    strategy: str = cfg.IMBALANCE_STRATEGY,
):
 
    strategy = strategy.lower()
    logger.info("Applying imbalance strategy: '%s'", strategy)

    if strategy == "smote":
        return apply_smote(X, y)
    elif strategy == "smote_gan":
        return apply_ganified_smote(X, y)
    elif strategy == "cost_sensitive":
        return apply_cost_sensitive(X, y)
    elif strategy == "gaussian_noise":
        return apply_gaussian_noise(X, y)
    else:
        raise ValueError(f"Unknown imbalance strategy: '{strategy}'. "
                         "Choose from: smote, smote_gan, cost_sensitive, gaussian_noise")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    np.random.seed(42)
    n = 1000
    X = pd.DataFrame(np.random.randn(n, 10), columns=[f"f{i}" for i in range(10)])
    y = pd.Series(np.random.choice([0, 1], size=n, p=[0.97, 0.03]), name="is_fraud")
    print(f"Original: {len(y)} rows, fraud rate: {y.mean():.3f}")

    Xs, ys = apply_smote(X, y)
    print(f"SMOTE:    {len(ys)} rows, fraud rate: {ys.mean():.3f}")

    Xg, yg, w = apply_cost_sensitive(X, y)
    print(f"Cost-sens: weight = {w:.2f}")

    print("\nImbalance strategy module OK.")
