"""Train XGBoost on Ames housing data and write all artifacts.

    python main.py                     # download (first run) → train → evaluate
    python main.py --force-download    # refresh the raw dataset

Outputs
-------
    data/raw.csv                 cached raw dataset
    models/model.joblib          preprocessor + XGBoost model + interval
    models/metadata.json         everything the web app needs (fields, metrics)
    report/metrics.json          metrics for all models
    report/importance.png        gain importance
    report/pred_vs_actual.png    test-set scatter
    report/residuals.png         error distribution
    report/learning_curve.png    boosting curve
    report/predictions_test.csv  per-house predictions
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.data import (
    CATEGORY_LABELS,
    CATEGORICAL_FEATURES,
    FEATURES,
    LABELS,
    NEIGHBORHOOD_LABELS,
    NUMERIC_FEATURES,
    PRESETS,
    QUALITY_WORDS,
    TARGET,
    UNITS,
    load_ames,
    pretty_feature,
)
from src.evaluate import (
    regression_metrics,
    save_importance,
    save_learning_curve,
    save_pred_vs_actual,
    save_residuals,
)
from src.features import make_preprocessor, split_data
from src.train import TrainConfig, train_xgb

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="House price prediction with XGBoost")
    p.add_argument("--data", type=str, default=str(ROOT / "data" / "raw.csv"))
    p.add_argument("--force-download", action="store_true", help="re-download the raw dataset")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outdir", type=str, default=str(ROOT))
    return p.parse_args(argv)


def _usd(value: float) -> str:
    return f"${value:,.0f}"


def _build_fields(df: pd.DataFrame) -> dict:
    """Describe every input for the form (type, range, options, default)."""
    fields: dict[str, dict] = {}

    for name in NUMERIC_FEATURES:
        values = df[name].dropna()
        spec: dict = {
            "type": "number",
            "label": LABELS[name],
            "default": int(round(float(values.median()))),
            "min": int(np.floor(values.min())),
            "max": int(np.ceil(values.max())),
            "step": 1,
        }
        if name in UNITS and UNITS[name]:
            spec["unit"] = UNITS[name]

        if name == "OverallQual":
            spec["type"] = "select"
            spec.pop("min")
            spec.pop("max")
            spec.pop("step")
            spec["options"] = [
                {"value": q, "label": f"{q} · {QUALITY_WORDS[q]}"} for q in range(1, 11)
            ]

        fields[name] = spec

    for name in CATEGORICAL_FEATURES:
        values = df[name].dropna().astype(str)
        if name == "Neighborhood":
            options = [
                {"value": v, "label": NEIGHBORHOOD_LABELS.get(v, v)}
                for v in sorted(values.unique(), key=lambda v: NEIGHBORHOOD_LABELS.get(v, v))
            ]
        else:
            labels = CATEGORY_LABELS.get(name, {})
            options = [
                {"value": v, "label": labels.get(v, v)} for v in sorted(values.unique())
            ]
        fields[name] = {
            "type": "select",
            "label": LABELS[name],
            "default": values.mode().iloc[0],
            "options": options,
        }

    return fields


def main(argv=None) -> dict:
    args = parse_args(argv)
    out = Path(args.outdir)
    for sub in ("data", "models", "report"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    df = load_ames(args.data, force=args.force_download)
    print(
        f"\nDataset   Ames Housing: {len(df):,} sales | "
        f"median {_usd(df[TARGET].median())} | "
        f"{len(FEATURES)} features ({len(NUMERIC_FEATURES)} numeric, {len(CATEGORICAL_FEATURES)} categorical)"
    )
    print(f"Source    OpenML 42165 (cached at {args.data})")

    split = split_data(df, test_size=args.test_size, val_size=args.val_size, seed=args.seed)
    print(
        f"Split     train {len(split['X_train']):,} | "
        f"validation {len(split['X_val']):,} | test {len(split['X_test']):,}"
    )

    # ---------------------------------------------------------- preprocessing
    pre = make_preprocessor()
    X_train = pre.fit_transform(split["X_train"])
    X_val = pre.transform(split["X_val"])
    X_test = pre.transform(split["X_test"])
    y_train, y_val, y_test = split["y_train"], split["y_val"], split["y_test"]
    y_test_raw = split["y_test_raw"]

    # -------------------------------------------------------------- baselines
    y_pred_mean = np.full_like(y_test, y_train.mean())
    linear = LinearRegression().fit(X_train, y_train)
    y_pred_linear = linear.predict(X_test)

    forest = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        max_features=0.6,
        n_jobs=-1,
        random_state=args.seed,
    ).fit(X_train, y_train)
    y_pred_forest = forest.predict(X_test)

    # ------------------------------------------------------------------ xgb
    print("\nTraining  XGBoost with early stopping on the validation set...")
    started = time.perf_counter()
    cfg = TrainConfig(seed=args.seed)
    model, evals = train_xgb(X_train, y_train, X_val, y_val, cfg)
    train_seconds = time.perf_counter() - started
    y_pred_xgb = model.predict(X_test)

    predictions = {
        "XGBoost": np.expm1(y_pred_xgb),
        "Linear regression": np.expm1(y_pred_linear),
        "Random forest": np.expm1(y_pred_forest),
        "Mean baseline": np.expm1(y_pred_mean),
    }
    metrics = {name: regression_metrics(y_test_raw, pred) for name, pred in predictions.items()}
    best_iteration = int(model.best_iteration)

    print(
        f"Trained   best iteration {best_iteration + 1} "
        f"(of {cfg.n_estimators}) in {train_seconds:.1f}s\n"
    )
    print(f"Test metrics (USD, {len(y_test_raw):,} held-out sales)")
    print(f"  {'model':<18}{'MAE':>10}{'RMSE':>10}{'MAPE':>8}{'R2':>8}")
    for name, m in metrics.items():
        print(
            f"  {name:<18}{_usd(m['MAE']):>10}{_usd(m['RMSE']):>10}"
            f"{m['MAPE_pct']:>7.1f}%{m['R2']:>8.4f}"
        )

    # ------------------------------------------------------------- artifacts
    importance = pd.Series(model.feature_importances_, index=pre.get_feature_names_out())
    importance = importance.sort_values(ascending=False)

    save_pred_vs_actual(y_test_raw, predictions["XGBoost"], metrics["XGBoost"], out / "report" / "pred_vs_actual.png")
    save_residuals(y_test_raw, predictions["XGBoost"], out / "report" / "residuals.png")
    save_importance(importance, out / "report" / "importance.png")
    save_learning_curve(evals, best_iteration, out / "report" / "learning_curve.png")

    # 80 % interval from the test residuals (in log space, so it is asymmetric).
    log_residuals = y_test - y_pred_xgb
    q10, q90 = np.quantile(log_residuals, [0.1, 0.9])

    bundle = {
        "preprocessor": pre,
        "model": model,
        "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
        "target_transform": "log1p",
        "residual_quantiles": {"q10": float(q10), "q90": float(q90)},
        "metrics": metrics,
        "best_iteration": best_iteration,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, out / "models" / "model.joblib")

    fields = _build_fields(df)
    metadata = {
        "dataset": {
            "name": "Ames Housing",
            "location": "Ames, Iowa",
            "rows": int(len(df)),
            "years": "2006–2010",
            "source": "OpenML 42165",
            "target": TARGET,
            "currency": "USD",
        },
        "fields": fields,
        "presets": PRESETS,
        "metrics": metrics,
        "model": {
            "name": "XGBoost",
            "best_iteration": best_iteration + 1,
            "n_estimators_cap": cfg.n_estimators,
            "learning_rate": cfg.learning_rate,
            "max_depth": cfg.max_depth,
            "train_seconds": round(train_seconds, 2),
        },
        "importance": [
            {"feature": pretty_feature(name), "gain": round(float(value), 4)}
            for name, value in importance.head(8).items()
        ],
        "test_rows": int(len(y_test_raw)),
        "trained_at": bundle["trained_at"],
    }
    with open(out / "models" / "metadata.json", "w") as fh:
        json.dump(metadata, fh, indent=2)

    report = {
        "data": metadata["dataset"],
        "model": metadata["model"],
        "metrics": metrics,
        "improvement_over_mean_pct": round(
            (metrics["Mean baseline"]["MAE"] - metrics["XGBoost"]["MAE"])
            / metrics["Mean baseline"]["MAE"]
            * 100,
            2,
        ),
        "residual_quantiles": bundle["residual_quantiles"],
        "test_rows": int(len(y_test_raw)),
    }
    with open(out / "report" / "metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)

    pd.DataFrame(
        {
            "actual": y_test_raw.round(0),
            "predicted": predictions["XGBoost"].round(0),
            "error": (predictions["XGBoost"] - y_test_raw).round(0),
        }
    ).to_csv(out / "report" / "predictions_test.csv", index=False)

    print(f"\nSaved     models/model.joblib, models/metadata.json, report/*.png")
    print(f"Next      python webapp/app.py  ->  http://127.0.0.1:5000\n")
    return report


if __name__ == "__main__":
    main()
