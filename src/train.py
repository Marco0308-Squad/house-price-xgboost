"""XGBoost training with early stopping."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from xgboost import XGBRegressor


@dataclass
class TrainConfig:
    n_estimators: int = 3000
    learning_rate: float = 0.03
    max_depth: int = 4
    min_child_weight: float = 2.0
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 100
    seed: int = 0


def train_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: TrainConfig,
) -> tuple[XGBRegressor, dict]:
    """Fit on log1p(price); early stop on the validation RMSE."""
    model = XGBRegressor(
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        min_child_weight=cfg.min_child_weight,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_lambda=cfg.reg_lambda,
        early_stopping_rounds=cfg.early_stopping_rounds,
        eval_metric="rmse",
        tree_method="hist",
        n_jobs=min(8, os.cpu_count() or 4),
        random_state=cfg.seed,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )
    return model, model.evals_result()
