"""Shared inference: load a saved bundle and estimate a price."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def load_bundle(path: str | Path = "models/model.joblib") -> dict:
    return joblib.load(path)


def predict_price(bundle: dict, values: dict) -> dict:
    """Predict sale price (and an 80 % interval) from a dict of feature values."""
    row = {}
    for feature in NUMERIC_FEATURES:
        row[feature] = float(values[feature])
    for feature in CATEGORICAL_FEATURES:
        row[feature] = str(values[feature])

    X = pd.DataFrame([row], columns=FEATURES)
    Xt = bundle["preprocessor"].transform(X)
    log_pred = float(bundle["model"].predict(Xt)[0])

    price = float(np.expm1(log_pred))
    q10 = float(bundle["residual_quantiles"]["q10"])
    q90 = float(bundle["residual_quantiles"]["q90"])
    low = float(np.expm1(log_pred + q10))
    high = float(np.expm1(log_pred + q90))

    sqft = row["GrLivArea"]
    return {
        "price": round(price, 0),
        "low": round(low, 0),
        "high": round(high, 0),
        "price_per_sqft": round(price / sqft, 1) if sqft > 0 else None,
        "interval_coverage": 0.8,
    }
