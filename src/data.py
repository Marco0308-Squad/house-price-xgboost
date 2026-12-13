"""Ames Housing data: download once, cache, clean, and define the schema.

The dataset is the classic Ames, Iowa house-sales table (OpenML id 42165):
1,460 sales between 2006 and 2010 with 80 property attributes.  We use a
curated set of 19 intuitive features that a human can actually fill in on a
web form.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ID = 42165
RAW_URL = "https://openml.org/data/v1/download/21754539/house_prices.arff"
TARGET = "SalePrice"

NUMERIC_FEATURES = [
    "OverallQual",
    "GrLivArea",
    "TotalBsmtSF",
    "GarageCars",
    "GarageArea",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "YearBuilt",
    "YearRemodAdd",
    "LotArea",
    "Fireplaces",
]

CATEGORICAL_FEATURES = [
    "Neighborhood",
    "BldgType",
    "CentralAir",
    "KitchenQual",
    "ExterQual",
    "GarageType",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LABELS = {
    "OverallQual": "Overall quality",
    "GrLivArea": "Above-ground living area",
    "TotalBsmtSF": "Basement area",
    "GarageCars": "Garage capacity",
    "GarageArea": "Garage area",
    "FullBath": "Full bathrooms",
    "HalfBath": "Half bathrooms",
    "BedroomAbvGr": "Bedrooms",
    "TotRmsAbvGrd": "Total rooms",
    "YearBuilt": "Year built",
    "YearRemodAdd": "Year remodelled",
    "LotArea": "Lot size",
    "Fireplaces": "Fireplaces",
    "Neighborhood": "Neighborhood",
    "BldgType": "Building type",
    "CentralAir": "Central air",
    "KitchenQual": "Kitchen quality",
    "ExterQual": "Exterior quality",
    "GarageType": "Garage type",
}

UNITS = {
    "GrLivArea": "sq ft",
    "TotalBsmtSF": "sq ft",
    "GarageArea": "sq ft",
    "LotArea": "sq ft",
    "GarageCars": "cars",
    "YearBuilt": "",
    "YearRemodAdd": "",
}

QUALITY_WORDS = {
    1: "Very poor",
    2: "Poor",
    3: "Fair",
    4: "Below average",
    5: "Average",
    6: "Above average",
    7: "Good",
    8: "Very good",
    9: "Excellent",
    10: "Luxury",
}

NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT & Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "Names": "North Ames",
    "NoRidge": "Northridge",
    "NPkVill": "Northpark Villa",
    "NridgHt": "Northridge Heights",
    "NWAldm": "Northwest Ames",
    "OldTown": "Old Town",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "SWISU": "South & West of ISU",
    "Timberg": "Timberland",
    "Veenker": "Veenker",
}

CATEGORY_LABELS = {
    "CentralAir": {"Y": "Yes", "N": "No"},
    "BldgType": {
        "1Fam": "Single-family",
        "2fmCon": "Two-family conversion",
        "Duplex": "Duplex",
        "Twnhs": "Townhouse (inside unit)",
        "TwnhsE": "Townhouse (end unit)",
    },
    "KitchenQual": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "ExterQual": {
        "Ex": "Excellent",
        "Gd": "Good",
        "TA": "Typical / average",
        "Fa": "Fair",
        "Po": "Poor",
    },
    "GarageType": {
        "Attchd": "Attached",
        "Detchd": "Detached",
        "BuiltIn": "Built-in",
        "CarPort": "Carport",
        "Basment": "Basement",
        "2Types": "Two types",
        "None": "None",
    },
}

PRESETS = {
    "Starter": {
        "OverallQual": 5,
        "GrLivArea": 1050,
        "TotalBsmtSF": 700,
        "GarageCars": 1,
        "GarageArea": 300,
        "FullBath": 1,
        "HalfBath": 0,
        "BedroomAbvGr": 2,
        "TotRmsAbvGrd": 5,
        "YearBuilt": 1955,
        "YearRemodAdd": 1995,
        "LotArea": 6000,
        "Fireplaces": 0,
        "Neighborhood": "OldTown",
        "BldgType": "1Fam",
        "CentralAir": "N",
        "KitchenQual": "TA",
        "ExterQual": "TA",
        "GarageType": "Detchd",
    },
    "Family": {
        "OverallQual": 7,
        "GrLivArea": 1850,
        "TotalBsmtSF": 1000,
        "GarageCars": 2,
        "GarageArea": 480,
        "FullBath": 2,
        "HalfBath": 1,
        "BedroomAbvGr": 3,
        "TotRmsAbvGrd": 7,
        "YearBuilt": 1994,
        "YearRemodAdd": 2004,
        "LotArea": 8500,
        "Fireplaces": 1,
        "Neighborhood": "CollgCr",
        "BldgType": "1Fam",
        "CentralAir": "Y",
        "KitchenQual": "Gd",
        "ExterQual": "Gd",
        "GarageType": "Attchd",
    },
    "Luxury": {
        "OverallQual": 9,
        "GrLivArea": 2800,
        "TotalBsmtSF": 1600,
        "GarageCars": 3,
        "GarageArea": 700,
        "FullBath": 3,
        "HalfBath": 1,
        "BedroomAbvGr": 4,
        "TotRmsAbvGrd": 10,
        "YearBuilt": 2005,
        "YearRemodAdd": 2005,
        "LotArea": 13000,
        "Fireplaces": 2,
        "Neighborhood": "NridgHt",
        "BldgType": "1Fam",
        "CentralAir": "Y",
        "KitchenQual": "Ex",
        "ExterQual": "Ex",
        "GarageType": "BuiltIn",
    },
}


def load_ames(cache_path: str | Path = "data/raw.csv", force: bool = False) -> pd.DataFrame:
    """Load the cleaned dataset, downloading and caching it on first use."""
    path = Path(cache_path)
    if path.exists() and not force:
        df = pd.read_csv(path)
    else:
        df = _download()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return _prepare(df)


def _download() -> pd.DataFrame:
    try:
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml(data_id=DATA_ID, as_frame=True, parser="auto")
        return bunch.frame
    except Exception:
        # Fallback: read the ARFF directly, no sklearn cache involved.
        from scipy.io import arff

        with urllib.request.urlopen(RAW_URL, timeout=120) as response:
            payload = response.read()
        data, _meta = arff.loadarff(io.BytesIO(payload))
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(
                    lambda v: v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v
                )
        return df


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")
        df[col] = df[col].where(df[col].notna(), None)
        df[col] = df[col].map(lambda v: str(v) if v is not None else None)

    # No garage is a meaningful category in Ames, not a missing value.
    df["GarageType"] = df["GarageType"].fillna("None")

    # Two well-known partial-sale outliers (huge houses, unusually low price).
    df = df[~((df["GrLivArea"] > 4000) & (df[TARGET] < 300_000))].reset_index(drop=True)

    # Basic sanity: positive living area and price.
    df = df[(df["GrLivArea"] > 0) & (df[TARGET] > 0)].reset_index(drop=True)
    return df


def pretty_feature(name: str) -> str:
    """Turn a model feature name into something a human can read."""
    for cat in CATEGORICAL_FEATURES:
        prefix = f"{cat}_"
        if name.startswith(prefix):
            raw = name[len(prefix):]
            return f"{LABELS.get(cat, cat)}: {CATEGORY_LABELS.get(cat, {}).get(raw, raw)}"
    return LABELS.get(name, name)
