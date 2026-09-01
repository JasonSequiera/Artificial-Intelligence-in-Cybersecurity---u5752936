"""
src/models/level2_ensemble.py — Level 2: XGBoost and LightGBM with Optuna tuning.

Implements the 'current industry standard for tabular fraud detection' per the
literature review §5.1 (Ghosh Dastidar et al. 2023; Almalki & Masud 2025).

Key design decisions:
  - Optuna-based Bayesian hyperparameter search (Almalki & Masud 2025)
  - AUC-PR as the primary tuning objective (not AUC-ROC or accuracy)
  - scale_pos_weight / is_unbalance for native imbalance handling
  - Early stopping on validation AUC-PR
"""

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


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series]   = None,
    params: Optional[dict]       = None,
    class_weight: float          = 1.0,
    save: bool = True,
) -> Tuple[object, Dict]:
    """
    Train an XGBoost classifier.

    Uses scale_pos_weight to handle class imbalance natively (cost-sensitive mode)
    or trains on pre-resampled data (SMOTE mode) when class_weight ≈ 1.0.
    """
    import xgboost as xgb
    from evaluation.metrics import evaluate_model

    base = {**cfg.XGB_BASE_PARAMS}
    if params:
        base.update(params)

    base["scale_pos_weight"] = class_weight

    logger.info("Training XGBoost (scale_pos_weight=%.2f)...", class_weight)

    # Build DMatrix for efficient memory use on large datasets
    X_tr = X_train.fillna(-999).values.astype(np.float32)
    y_tr = y_train.values.astype(np.float32)

    eval_set = []
    if X_val is not None and y_val is not None:
        X_vl = X_val.fillna(-999).values.astype(np.float32)
        eval_set = [(X_vl, y_val.values)]

    model = xgb.XGBClassifier(
        **base,
        n_estimators=1000,
        early_stopping_rounds=30 if eval_set else None,
    )
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_tr, y_tr)] + eval_set if eval_set else None,
        verbose=False,
    )

    metrics = {}
    if X_val is not None and y_val is not None:
        y_prob = model.predict_proba(X_val.fillna(-999).values.astype(np.float32))[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = evaluate_model(y_val, y_pred, y_prob, model_name="XGBoost")

    if save:
        path = cfg.MODELS_DIR / "level2_xgb.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)
        logger.info("Saved XGBoost to %s", path)

    return model, metrics


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = cfg.XGB_OPTUNA_TRIALS,
    random_state: int = cfg.RANDOM_STATE,
) -> dict:
    """
    Bayesian hyperparameter optimisation for XGBoost using Optuna.
    Maximises AUC-PR on the validation set.
    """
    import optuna
    import xgboost as xgb
    from sklearn.metrics import average_precision_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "max_depth":         trial.suggest_int("max_depth", 3, 10),
            "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "n_estimators":      trial.suggest_int("n_estimators", 100, 1000, step=100),
            "min_child_weight":  trial.suggest_int("min_child_weight", 1, 10),
            "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "gamma":             trial.suggest_float("gamma", 0.0, 5.0),
        }
        params.update(cfg.XGB_BASE_PARAMS)

        model = xgb.XGBClassifier(**params, verbosity=0)
        model.fit(X_train.fillna(-999), y_train, verbose=False)
        probs = model.predict_proba(X_val.fillna(-999))[:, 1]
        return average_precision_score(y_val, probs)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    logger.info("XGBoost best params (AUC-PR=%.4f): %s", study.best_value, best)
    return best


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series]   = None,
    params: Optional[dict]       = None,
    class_weight: float          = 1.0,
    save: bool = True,
) -> Tuple[object, Dict]:
    """Train a LightGBM classifier with optional validation-based early stopping."""
    import lightgbm as lgb
    from evaluation.metrics import evaluate_model

    base = {**cfg.LGB_BASE_PARAMS}
    if params:
        base.update(params)
    base["scale_pos_weight"] = class_weight

    logger.info("Training LightGBM (scale_pos_weight=%.2f)...", class_weight)

    has_val = X_val is not None and y_val is not None

    fit_kwargs = {}
    callbacks  = [lgb.log_evaluation(period=-1)]
    if has_val:
        fit_kwargs["eval_X"] = X_val.fillna(-999)
        fit_kwargs["eval_y"] = y_val
        callbacks.append(lgb.early_stopping(30, verbose=False))

    model = lgb.LGBMClassifier(**base, n_estimators=1000)
    model.fit(
        X_train.fillna(-999), y_train,
        callbacks=callbacks,
        **fit_kwargs,
    )

    metrics = {}
    if X_val is not None and y_val is not None:
        y_prob = model.predict_proba(X_val.fillna(-999))[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = evaluate_model(y_val, y_pred, y_prob, model_name="LightGBM")

    if save:
        path = cfg.MODELS_DIR / "level2_lgb.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)
        logger.info("Saved LightGBM to %s", path)

    return model, metrics


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = cfg.LGB_OPTUNA_TRIALS,
    random_state: int = cfg.RANDOM_STATE,
) -> dict:
    """Bayesian hyperparameter optimisation for LightGBM using Optuna."""
    import lightgbm as lgb
    import optuna
    from sklearn.metrics import average_precision_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "num_leaves":         trial.suggest_int("num_leaves", 20, 300),
            "max_depth":          trial.suggest_int("max_depth", 3, 12),
            "learning_rate":      trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "n_estimators":       trial.suggest_int("n_estimators", 100, 1000, step=100),
            "min_child_samples":  trial.suggest_int("min_child_samples", 5, 100),
            "subsample":          trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":   trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha":          trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda":         trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        params.update(cfg.LGB_BASE_PARAMS)

        model = lgb.LGBMClassifier(**params)
        model.fit(X_train.fillna(-999), y_train,
                  eval_X=X_val.fillna(-999),
                  eval_y=y_val,
                  callbacks=[lgb.early_stopping(20, verbose=False),
                              lgb.log_evaluation(period=-1)])
        probs = model.predict_proba(X_val.fillna(-999))[:, 1]
        return average_precision_score(y_val, probs)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = study.best_params
    logger.info("LightGBM best params (AUC-PR=%.4f): %s", study.best_value, best)
    return best


def get_feature_importance(model, feature_names: list, top_n: int = cfg.TOP_FEATURES_N,
                           model_name: str = "") -> pd.DataFrame:
    """Extract feature importances from XGBoost or LightGBM model."""
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif hasattr(model, "booster_") and hasattr(model.booster_, "feature_importance"):
        imp = model.booster_.feature_importance(importance_type="gain")
    else:
        logger.warning("Cannot extract feature importances from %s", type(model))
        return pd.DataFrame()

    df = pd.DataFrame({"feature": feature_names, "importance": imp})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    logger.info("Top %d %s features:\n%s", top_n, model_name, df.head(top_n).to_string())
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from sklearn.datasets import make_classification

    X_d, y_d = make_classification(n_samples=5000, n_features=20, n_informative=10,
                                    weights=[0.97, 0.03], random_state=42)
    X_df  = pd.DataFrame(X_d, columns=[f"f{i}" for i in range(20)])
    y_ser = pd.Series(y_d, name="is_fraud")
    split = 4000

    xgb_m, xgb_met = train_xgboost(X_df[:split], y_ser[:split],
                                     X_df[split:], y_ser[split:],
                                     class_weight=32.0, save=False)
    lgb_m, lgb_met = train_lightgbm(X_df[:split], y_ser[:split],
                                      X_df[split:], y_ser[split:],
                                      class_weight=32.0, save=False)
    print("XGBoost:", xgb_met)
    print("LightGBM:", lgb_met)
    print("\nLevel 2 ensemble module OK.")
