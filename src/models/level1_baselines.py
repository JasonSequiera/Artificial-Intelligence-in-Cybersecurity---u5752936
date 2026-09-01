"""
src/models/level1_baselines.py — Level 1: Interpretable baseline models.

Implements Logistic Regression and Random Forest as the baseline tier of the
three-level model hierarchy (lit review §5.1, Ghosh Dastidar et al. 2023).

Both models:
  - Use balanced class weights (not accuracy-optimised)
  - Are evaluated with AUC-PR, F1, Recall, MCC — no accuracy
  - Produce SHAP explanations via src/explainability/shap_analysis.py
  - Save fitted model artefacts to results/models/
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config as cfg
from evaluation.metrics import evaluate_model

logger = logging.getLogger(__name__)


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series]   = None,
    params: dict = cfg.LR_PARAMS,
    save: bool = True,
) -> Tuple[Pipeline, Dict]:
    """
    Train a Logistic Regression model within an sklearn Pipeline (includes scaling).

    Logistic Regression requires feature scaling; the Pipeline ensures the scaler
    is fitted only on training data and applied consistently to validation/test sets.

    Returns (fitted_pipeline, metrics_dict).
    """
    logger.info("Training Logistic Regression...")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(**params)),
    ])

    pipeline.fit(X_train.fillna(0), y_train)

    metrics = {}
    if X_val is not None and y_val is not None:
        y_prob = pipeline.predict_proba(X_val.fillna(0))[:, 1]
        y_pred = pipeline.predict(X_val.fillna(0))
        metrics = evaluate_model(y_val, y_pred, y_prob, model_name="LogisticRegression")

    if save:
        path = cfg.MODELS_DIR / "level1_lr.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(pipeline, f)
        logger.info("Saved LogisticRegression to %s", path)

    return pipeline, metrics


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = cfg.CV_FOLDS,
    random_state: int = cfg.RANDOM_STATE,
) -> dict:
    """Grid search over C and penalty for LR."""
    param_grid = {
        "lr__C":       [0.01, 0.1, 1.0, 10.0],
        "lr__penalty": ["l1", "l2"],
        "lr__solver":  ["liblinear"],
    }
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000,
                                  random_state=random_state)),
    ])
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = GridSearchCV(pipeline, param_grid, scoring="average_precision",
                          cv=cv, n_jobs=-1, verbose=1)
    search.fit(X_train.fillna(0), y_train)
    logger.info("LR best params: %s | AUC-PR: %.4f",
                search.best_params_, search.best_score_)
    return search.best_params_


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series]   = None,
    params: dict = cfg.RF_PARAMS,
    save: bool = True,
) -> Tuple[RandomForestClassifier, Dict]:
    """
    Train a Random Forest classifier.

    RF does not require scaling. class_weight='balanced' is set by default to handle
    imbalance at the model level (in addition to any oversampling applied upstream).
    """
    logger.info("Training Random Forest (n_estimators=%d)...", params["n_estimators"])

    rf = RandomForestClassifier(**params)
    rf.fit(X_train.fillna(0), y_train)

    metrics = {}
    if X_val is not None and y_val is not None:
        y_prob = rf.predict_proba(X_val.fillna(0))[:, 1]
        y_pred = rf.predict(X_val.fillna(0))
        metrics = evaluate_model(y_val, y_pred, y_prob, model_name="RandomForest")

    if save:
        path = cfg.MODELS_DIR / "level1_rf.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(rf, f)
        logger.info("Saved RandomForest to %s", path)

    return rf, metrics


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = cfg.CV_FOLDS,
    random_state: int = cfg.RANDOM_STATE,
) -> dict:
    """Grid search over key RF hyperparameters."""
    param_grid = {
        "n_estimators": [100, 300, 500],
        "max_depth":    [None, 10, 20],
        "min_samples_leaf": [1, 2, 5],
    }
    rf = RandomForestClassifier(class_weight="balanced", n_jobs=-1,
                                random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = GridSearchCV(rf, param_grid, scoring="average_precision",
                          cv=cv, n_jobs=-1, verbose=1)
    search.fit(X_train.fillna(0), y_train)
    logger.info("RF best params: %s | AUC-PR: %.4f",
                search.best_params_, search.best_score_)
    return search.best_params_


def get_rf_feature_importance(
    model: RandomForestClassifier,
    feature_names: list,
    top_n: int = cfg.TOP_FEATURES_N,
) -> pd.DataFrame:
    """Extract and rank Random Forest feature importances (Gini impurity)."""
    importances = pd.DataFrame({
        "feature":    feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    logger.info("Top %d RF features:\n%s", top_n, importances.head(top_n).to_string())
    return importances


def cross_validate_level1(
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = cfg.CV_FOLDS,
    random_state: int = cfg.RANDOM_STATE,
) -> Dict:
    """
    Run stratified k-fold cross-validation for both Level 1 models.
    Returns a dict of mean metrics per model for the ablation table.
    """
    from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    results = {}
    for name, model in [
        ("LR", Pipeline([("scaler", StandardScaler()),
                          ("lr", LogisticRegression(**cfg.LR_PARAMS))])),
        ("RF", RandomForestClassifier(**cfg.RF_PARAMS)),
    ]:
        logger.info("Cross-validating %s...", name)
        probas = cross_val_predict(model, X.fillna(0), y, cv=cv,
                                   method="predict_proba", n_jobs=-1)[:, 1]
        preds  = (probas >= 0.5).astype(int)
        results[name] = {
            "aucpr":   round(average_precision_score(y, probas), 4),
            "f1":      round(f1_score(y, preds), 4),
            "mcc":     round(matthews_corrcoef(y, preds), 4),
        }
        logger.info("%s CV results: %s", name, results[name])

    return results


def load_model(name: str) -> object:
    """Load a previously saved Level 1 model from disk."""
    path = cfg.MODELS_DIR / f"level1_{name}.pkl"
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Loaded model from %s", path)
    return model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from sklearn.datasets import make_classification

    X_demo, y_demo = make_classification(
        n_samples=5000, n_features=20, n_informative=10,
        weights=[0.97, 0.03], random_state=42
    )
    X_df = pd.DataFrame(X_demo, columns=[f"f{i}" for i in range(20)])
    y_ser = pd.Series(y_demo, name="is_fraud")

    split = int(0.8 * len(X_df))
    lr, lr_metrics = train_logistic_regression(
        X_df[:split], y_ser[:split], X_df[split:], y_ser[split:], save=False
    )
    rf, rf_metrics = train_random_forest(
        X_df[:split], y_ser[:split], X_df[split:], y_ser[split:], save=False
    )
    print("LR metrics:", lr_metrics)
    print("RF metrics:", rf_metrics)
    print("\nLevel 1 baselines module OK.")
