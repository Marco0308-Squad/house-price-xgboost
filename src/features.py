"""Preprocessing pipeline and data splitting.

Trees do not need scaling, so numeric columns only get median imputation.
Categorical columns get mode imputation + one-hot encoding.  The whole thing
is a ``ColumnTransformer`` that can be pickled and reused at inference time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET


def make_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )


def split_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.15, seed: int = 42) -> dict:
    """Chronology does not apply here (iid sales), so split randomly.

    Returns train / validation / test frames plus the log1p target used by
    the models.
    """
    X = df[FEATURES].copy()
    y = df[TARGET].to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=seed
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": np.log1p(y_train),
        "y_val": np.log1p(y_val),
        "y_test": np.log1p(y_test),
        "y_train_raw": y_train,
        "y_test_raw": y_test,
    }
