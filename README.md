# House Price Prediction — XGBoost + Flask

A small end-to-end regression project: predict the sale price of a house from 19
property details, then use it from a web page.

- **Data** — Ames Housing (OpenML 42165): 1,460 real home sales in Ames, Iowa, 2006–2010
- **Model** — XGBoost gradient-boosted trees, `log1p(price)` target, early stopping
- **Web app** — Flask + vanilla JS, live estimate as you edit the form, 80 % interval

![dashboard](webapp/dashboard.png)

## Results

Held-out test set: 292 sales the model never saw during training.

| Model | MAE | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|
| **XGBoost** | **$15,994** | **$22,244** | **10.0 %** | **0.910** |
| Random forest | $17,556 | $24,686 | 10.8 % | 0.890 |
| Linear regression | $17,210 | $23,646 | 10.6 % | 0.899 |
| Mean baseline | $57,045 | $76,335 | 34.4 % | −0.055 |

Typical error is about **$16k on a $163k median house** (≈10 %), and the model
cuts error by **72 %** compared with always predicting the average price.

What drives the estimate (XGBoost gain importance; one-hot columns summed):

| Feature | Gain |
|---|---:|
| Overall quality | 0.232 |
| Exterior quality | 0.123 |
| Central air | 0.160 |
| Garage capacity | 0.074 |
| Above-ground living area | 0.037 |
| Kitchen quality | 0.048 |
| Fireplaces | 0.027 |
| Year built | 0.017 |

## Quickstart

```bash
cd house-price-xgboost
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py            # ~3 s on CPU: download → train → evaluate → save
python webapp/app.py      # dashboard on http://127.0.0.1:5001
```

Command-line estimates:

```bash
python predict.py --preset Family
python predict.py --json '{"GrLivArea": 2200, "OverallQual": 8, "Neighborhood": "NridgHt"}'
```

## How it works

**Features (19).** 13 numeric (`OverallQual`, `GrLivArea`, `TotalBsmtSF`,
`GarageCars`, `GarageArea`, `FullBath`, `HalfBath`, `BedroomAbvGr`,
`TotRmsAbvGrd`, `YearBuilt`, `YearRemodAdd`, `LotArea`, `Fireplaces`) and
6 categorical (`Neighborhood`, `BldgType`, `CentralAir`, `KitchenQual`,
`ExterQual`, `GarageType`). They were chosen so a person can actually fill in a
form — no `PoolQC`/`MiscFeature` columns that are missing for 99 % of houses.

**Preprocessing.** Numeric columns get median imputation (trees don't need
scaling). Categorical columns get mode imputation + one-hot encoding with
`handle_unknown="ignore"`. The whole `ColumnTransformer` is pickled with the
model, so training and serving use exactly the same transformation.

**Target.** Prices are skewed, so the model learns `log1p(SalePrice)` and
predictions are converted back with `expm1`. This also keeps errors
proportional (a $10k miss matters less on a $500k house than on a $100k one).

**Training.** `XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=4,
subsample=0.8, colsample_bytree=0.8, reg_lambda=1)`. Early stopping (100 rounds)
on the validation RMSE picked iteration 332, so the model stops long before the
3,000-tree cap — that is the regularisation doing its job.

**Interval.** The 10th and 90th percentiles of the test residuals (in log space)
give an asymmetric 80 % range around each estimate. It is a simple empirical
interval, not a calibrated probabilistic model.

**Split.** 70 % train (991) / 15 % validation (175) / 15 % test (292), random
because the rows are independent sales, not a time series.

Two partial-sale outliers (over 4,000 sq ft sold under $300k) are dropped during
cleaning, leaving 1,458 rows.

## Project layout

```
house-price-xgboost/
├── main.py                 # download → preprocess → train → evaluate → save
├── predict.py              # CLI estimator (presets or JSON)
├── src/
│   ├── data.py             # dataset download/cache, feature schema, labels, presets
│   ├── features.py         # ColumnTransformer + train/val/test split
│   ├── train.py            # XGBoost training with early stopping
│   ├── evaluate.py         # metrics, baselines, plots
│   └── inference.py        # shared prediction helper (CLI + web app)
├── webapp/
│   ├── app.py              # Flask server: /api/meta, /api/predict
│   ├── templates/index.html
│   └── static/             # style.css, app.js
├── data/raw.csv            # cached dataset (created on first run)
├── models/
│   ├── model.joblib        # preprocessor + model + residual quantiles
│   └── metadata.json       # form fields, presets, metrics for the UI
└── report/
    ├── metrics.json        # all numbers from the run
    ├── pred_vs_actual.png  # test-set scatter
    ├── residuals.png       # error distribution
    ├── importance.png      # feature importance
    └── learning_curve.png  # boosting curve with the early-stop point
```

## Web app

`python webapp/app.py` starts a Flask server on **http://127.0.0.1:5001**:

- **Form** — all 19 fields pre-filled with dataset medians/modes; three presets
  (Starter / Family / Luxury); every edit re-predicts after a 160 ms debounce.
- **Estimate panel** — price, 80 % range, price per sq ft, living area.
- **Accuracy card** — test R², MAE, RMSE and the full baseline table.
- **API** — `GET /api/meta` (fields, options, presets, metrics) and
  `POST /api/predict` (feature values → price + interval). The frontend only
  talks to these two endpoints, so another client can reuse the same backend.

Server-side validation clamps numbers to the training range and rejects
unknown categories, so a malformed request returns a 400 instead of a crashed
prediction.

## Limitations

- Trained on Ames, Iowa, 2006–2010. Prices are in that market's dollars; do not
  read the output as today's value in another city.
- 19 features only. Lot shape, basement quality, porch area and similar details
  are ignored, so unusual homes get wider errors.
- The 80 % interval is empirical from test residuals, not a guarantee.
- Demo project — not a substitute for a professional appraisal.

## Requirements

Python ≥ 3.10, `xgboost`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`,
`flask`, `joblib`. CPU is enough; training takes a few seconds.
