# AutoValuate - Used Car Price Prediction

An end-to-end machine-learning product that estimates the resale price of a used car in India, gives an **80% prediction range whose coverage was checked on held-out data**, and explains each estimate with SHAP contributions.

**Stack:** Python · pandas · scikit-learn · CatBoost · XGBoost · FastAPI · React + Vite · Recharts · pytest · Vitest · Playwright

**Live demo:** *not deployed yet - see [Deployment](#deployment).* &nbsp;·&nbsp; **API docs:** `/docs` on the backend

![Estimator](docs/screenshots/desktop-estimate.png)

---

## 1. Problem

A used car's asking price depends on its make and model, age, usage and specifications, and on listing prices that span almost three orders of magnitude (₹40,000 to ₹3.95 crore). The goal is an estimator that is accurate in **relative** terms across that whole range, is honest about its uncertainty, and can explain itself.

## 2. Dataset

`data/cardekho_dataset.csv` - **CarDekho used-car listings**, 15,411 rows (unchanged from v1; SHA-256 recorded in `artifacts/model_metadata.json`).

| Column | Type | Notes |
|---|---|---|
| `brand`, `model` | categorical | 32 brands, 120 models |
| `vehicle_age` | int | years since manufacture |
| `km_driven` | int | odometer |
| `seller_type` | categorical | Individual / Dealer / Trustmark Dealer |
| `fuel_type` | categorical | Petrol, Diesel, CNG, LPG, Electric |
| `transmission_type` | categorical | Manual / Automatic |
| `mileage`, `engine`, `max_power`, `seats` | numeric | kmpl, cc, bhp |
| **`selling_price`** | int | **target**, ₹ (listed asking price) |

`car_name` equals `brand + model` for 100% of rows and is dropped. There are no missing values in the raw file, but the audit found records that are present and wrong (next section).

## 3. What changed from v1

The original repository was a single notebook (committed without outputs), an empty duplicate notebook and a pickled model. The full audit is in [`reports/AUDIT.md`](reports/AUDIT.md). The headline problems:

- **Leakage and an inflated score:** the top 1% of prices and km were removed using thresholds computed on the full data *before* splitting, which also removed the hardest cars from the test set.
- **Blind outlier removal:** the removed rows were genuine S-Class, Porsche and Rolls-Royce listings.
- **Undetected data errors:** 22 rows had the price copied into `km_driven`, plus odometers of up to 3.8 million km.
- **Strongest signal dropped:** the `model` column (120 levels) was discarded.
- **Fake range:** a fixed "±8% expected range" was shown. In reality only 43% of test cars fell inside it.

### Like-for-like comparison (same held-out test cars)

The v1 recipe was retrained on the new training split with `src/baseline_original.py`.

| Setup | MAE | RMSE | RMSLE | R² | Median % error |
|---|---:|---:|---:|---:|---:|
| v1 recipe, full test set | ₹1,21,995 | ₹7,15,799 | 0.1777 | 0.560 | 10.0% |
| v1 recipe, top 1% removed (as v1 reported) | ₹86,338 | ₹1,48,842 | 0.1648 | 0.940 | 9.9% |
| **v2 CatBoost, full test set** | **₹1,00,981** | **₹5,88,818** | **0.1647** | **0.702** | **9.8%** |
| v2 CatBoost, top 1% removed | ₹83,603 | ₹1,40,623 | 0.1617 | 0.946 | 9.8% |

On the full test set, v2 cuts MAE by 17% and RMSE by 18%. The improvement in typical percentage error is small, and I'm presenting it as such.

## 4. Architecture

```
Car_Price_Prediction_Model/
├── data/cardekho_dataset.csv          original dataset (unchanged)
├── notebooks/
│   ├── Car_Price_Prediction_original.ipynb   v1 notebook, preserved
│   └── Car_Price_Prediction_Analysis.ipynb   walkthrough of v2 results (executed)
├── src/
│   ├── preprocessing.py   cleaning rules, FeatureEngineer, ColumnTransformer pipelines
│   ├── models.py          sklearn-compatible CatBoost (native categoricals) wrapper
│   ├── metrics.py         MAE/MSE/RMSE/RMSLE/R²/MAPE/MdAPE in rupees
│   ├── train.py           full experiment + training pipeline -> artifacts/, reports/
│   ├── predict.py         inference: validation, prediction, intervals, SHAP factors
│   ├── explain.py         TreeSHAP contributions aggregated to input features
│   ├── baseline_original.py   v1 recipe on the v2 split (fair comparison)
│   ├── diagnostics.py     test-set diagnostics (largest errors, subsets)
│   └── report.py          writes reports/RESULTS.md from recorded outputs
├── artifacts/             model.joblib, model_metadata.json, analytics.json
├── reports/               AUDIT.md, RESULTS.md, figures/, CSV/JSON experiment logs
├── backend/app/           FastAPI: main.py, schemas.py, services/model_service.py
├── frontend/              React + Vite app (src/pages, src/components, public/analytics.json)
├── tests/                 pytest suites + e2e/run_e2e.py (Playwright)
├── docs/                  DEPLOYMENT.md, screenshots/
├── render.yaml            Render Blueprint (API)
└── requirements.txt       pinned training/dev environment
```

```
React (Vercel) ── POST /predict ──► FastAPI (Render) ──► CarPricePredictor ──► model.joblib
      │                                    │                (validation, same       (full sklearn
      └── /analytics.json (static)         └── /options, /metadata, /health          pipeline)
```

The API loads the pipeline once at startup. The frontend never re-implements preprocessing: it sends raw values and the saved pipeline does the rest.

## 5. Data preprocessing

**Split first.** The data is split 80/20, stratified on price deciles, with seed 42. Every learned step lives inside one scikit-learn `Pipeline` / `ColumnTransformer`, so in 5-fold CV it is refitted on each training fold, and the API applies exactly the same transformations.

**Cleaning.** These are fixed domain rules, not fitted to the data, so applying them before the split doesn't leak:

| Rule | Rows |
|---|---:|
| Exact duplicates removed | 167 |
| `km_driven == selling_price` (copy error) → missing | 22 |
| > 75,000 km/year (implausible odometer) → missing | 12 |
| `seats == 0` → missing | 2 |
| `ISUZU` → `Isuzu` | 2 |

**Outliers were investigated, not deleted.** IQR flags about 9% of prices, but those are genuine luxury cars ([`reports/top_priced_listings.csv`](reports/top_priced_listings.csv), [`figures/outliers_boxplots.png`](reports/figures/outliers_boxplots.png)). They're kept, and their influence is handled with a log target and tree models.

**Encoding and scaling.**
- **Numerics:** median imputation. Linear models additionally get log-compression of skewed columns and a `StandardScaler`.
- **Low-cardinality categoricals:** one-hot encoded. Brands with fewer than 20 training rows become `infrequent`, which also catches unseen categories.
- **`model` (120 levels):** kept, using scikit-learn's cross-fitted `TargetEncoder` (no row sees its own target) or CatBoost's native ordered target statistics.

**Target.** Price skewness is 2.9, or 0.3 after `log1p`. Training uses `TransformedTargetRegressor(log1p/expm1)`, and every metric is computed in rupees after back-transforming.

**Multicollinearity.** Engine and max power have VIFs of about 6.5 and 4.6. That matters for reading linear coefficients, not for tree-model predictions.

## 6. Feature engineering

Two features with a mechanical link to value were tested by ablation on identical folds, using the best model:

| Feature set | CV RMSLE |
|---|---:|
| Original v1 features (brand only, no `model`) | 0.1688 ± 0.0023 |
| + `model` (target-encoded) | 0.1647 ± 0.0022 |
| + engineered only (`km_per_year`, `bhp_per_litre`) | 0.1690 ± 0.0023 |
| + `model` + engineered (selected) | 0.1646 ± 0.0023 |

Keeping `model` is the real gain. The engineered ratios move RMSLE by 0.0001, well inside fold noise, so they're reported as **no meaningful effect**. They're kept only because the pre-declared rule picks the lowest CV score.

## 7. Models compared

All 13 configurations used identical 5-fold CV on the training set, a log target, and untuned defaults. Full table: [`reports/RESULTS.md`](reports/RESULTS.md).

| Model | CV RMSLE | CV MAE | CV R² | Median % err |
|---|---:|---:|---:|---:|
| **CatBoost (one-hot + target enc.)** | **0.1646** | ₹94,169 | 0.920 | 9.5% |
| CatBoost (native categorical) | 0.1658 | ₹96,491 | 0.923 | 9.6% |
| HistGradientBoosting | 0.1669 | ₹96,217 | 0.917 | 9.6% |
| XGBoost | 0.1672 | ₹94,707 | 0.908 | 9.5% |
| Gradient Boosting | 0.1677 | ₹97,893 | 0.912 | 9.9% |
| Extra Trees | 0.1712 | ₹96,014 | 0.897 | 9.6% |
| Random Forest | 0.1725 | ₹98,064 | 0.896 | 9.8% |
| Ridge / Linear | 0.1976 | ₹1,23,631 | 0.844 | 11.8% |
| ElasticNet / Lasso | 0.198-0.199 | ₹1,24,000 | 0.84 | 12.0% |
| Decision Tree | 0.1988 | ₹1,16,937 | 0.862 | 11.2% |
| Dummy (median) | 0.6893 | ₹3,98,032 | -0.067 | 36.6% |

**CatBoost's native categorical handling vs one-hot + target encoding:** with the same leakage-safe encoders as the other models, CatBoost scored slightly better (0.1646 vs 0.1658) and fitted 3× faster. Native handling offered no advantage on this dataset.

![Model comparison](reports/figures/model_comparison.png)

## 8. Cost functions and evaluation

| Metric | What it means for car prices |
|---|---|
| **MAE** | Typical rupee miss. Easy to communicate, but dominated by mid-priced cars. |
| **MSE / RMSE** | Squares errors, so a single luxury-car miss dominates. Useful for spotting tail risk. |
| **RMSLE** (primary) | Error on log price, i.e. relative error. ₹50k off a ₹3L car counts like ₹5L off a ₹30L car. Valid because all targets and predictions are positive (predictions are clipped at ₹1). |
| **R²** | Share of variance explained. Unitless and heavily influenced by the price spread, so never used on its own. |
| **MAPE / median APE** | Percentage error. Safe here because the cheapest listing is ₹40,000, so there are no near-zero denominators. |

**Loss and objective comparison (CV, on CatBoost, with an XGBoost cross-check):**

| Objective | CV RMSLE | CV MAE |
|---|---:|---:|
| **Squared error on log price** | **0.1646** | ₹94,169 |
| Absolute error on log price | 0.1660 | ₹95,491 |
| Huber on centred log price | 0.1686 | ₹97,949 |
| Squared error on raw rupees | 0.1697 | ₹95,637 |
| XGBoost, squared error (log) | 0.1672 | ₹94,707 |
| XGBoost, pseudo-Huber (centred log) | 0.1713 | ₹98,484 |

- **Squared error on raw rupees** lets a few luxury cars dominate the fit and is worst on relative error.
- **Log-scale squared error** wins on both RMSLE and MAE.
- **Huber needs a centred target.** Its capped gradient can't climb from a starting prediction of 0 to log prices around 13. The target is therefore shifted by a fixed constant of 13, chosen a priori rather than learned, so it introduces no leakage.
- **Quantile loss** was used for the interval comparison (section 11).

**Retransformation bias.** `expm1(prediction)` estimates the median, not the mean. A Duan smearing factor of 1.0125 was evaluated on out-of-fold predictions. It lowered RMSE but raised MAE, so under the pre-declared rule (apply only if both improve) it was **not applied**.

## 9. Hyperparameter tuning

The top two models by CV RMSLE were tuned:
- `RandomizedSearchCV` with 5-fold CV and RMSLE scoring. Iterations were capped by a time budget.
- A focused grid around the best learning rate and depth.

| Model | Search | CV RMSLE | Time | Best parameters |
|---|---|---:|---:|---|
| **CatBoost (one-hot + TE)** | 20 random + 9 focused | **0.1646** | 5.2 min | depth 5, 1600 iterations, lr 0.056, l2 10, bagging temp 0.5 |
| CatBoost (native) | 9 random + 9 focused | 0.1654 | 13.6 min | depth 7, 1200 iterations, lr 0.035, l2 3, bagging temp 0.5 |

To be clear: **tuning did not beat the defaults** (0.1646 → 0.1646). The improvement over v1 comes from the data and pipeline work, not from tuning.

## 10. Final model and test results

**CatBoost (one-hot + cross-fitted target encoding), log target, squared error.** It was selected by the lowest CV RMSLE, and the test set was scored once, after every decision.

| Held-out test (3,049 cars) | Value |
|---|---:|
| MAE | ₹1,00,981 |
| RMSE | ₹5,88,818 |
| RMSLE | 0.1647 (CV 0.1646 ± 0.0023) |
| MAPE / median APE | 12.4% / 9.8% |
| Within ±10% | 50.7% |
| R² | 0.702 |
| R² excluding 2 cars of brands unseen in training | 0.953 |
| R² on log price | 0.942 |

**Why R² is 0.70.** The dataset's only Ferrari (₹3.95 Cr) landed in the test set, so the model had never seen the brand. It was estimated at ₹85 L, and that single car accounts for **91% of the test set's squared error**. It's reported rather than quietly removed.

**Error by segment** (median % error): about 7% for cars 0-3 years old and 15% for cars over 11 years; 14% under ₹3 L and about 9% for ₹5-15 L. See [`reports/RESULTS.md` §9](reports/RESULTS.md).

## 11. Prediction intervals

Each estimate comes with an 80% **split-conformal prediction interval**:
- The absolute log residuals from 5-fold out-of-fold predictions are grouped into four bands by predicted price (Mondrian conformal).
- Each band's conformal quantile sets the interval width, so the width adapts to the price level.

| | Coverage (target 80%) |
|---|---:|
| Held-out test, overall | **80.5%** |
| Test, by price band | 80.0% · 80.1% · 82.5% · 79.3% |
| Quantile regression (HistGB, OOF) | 72.2% (under-covers, rejected) |

The median interval width is about 36% of the estimate. This is a **prediction interval** for one car's price. It is not a confidence interval for a model parameter, and the coverage is an average per band, not a per-car guarantee.

## 12. Explainability

- **Permutation importance** on the test set (increase in RMSLE): vehicle age 0.29, max power 0.22, model 0.19, engine 0.06, km driven 0.02.
- **Mean |SHAP|** on 1,500 test cars, plus **per-prediction TreeSHAP** factors in the API and UI (the model's own exact implementation, no `shap` dependency).
- **Residual diagnostics:** actual vs predicted, relative-error distribution, residuals vs predicted, and error by segment.

These describe associations the model learned from listings, not causal effects.

![Feature importance](reports/figures/feature_importance.png)
![Residuals](reports/figures/residual_diagnostics.png)

## 13. Screenshots

All screenshots were captured by the Playwright end-to-end test against the real backend and model.

| Landing | Analytics - model performance |
|---|---|
| ![](docs/screenshots/desktop-home.png) | ![](docs/screenshots/desktop-analytics-model.png) |
| **Analytics - market data** | **Mobile estimator** |
| ![](docs/screenshots/desktop-analytics-market.png) | <img src="docs/screenshots/mobile-estimate.png" width="260"> |

## 14. API

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness and model version |
| `GET /metadata` | Model name, parameters, metrics, interval calibration, input schema, library versions |
| `GET /options` | Brands → models (with typical specs), allowed categorical values, input schema |
| `GET /analytics` | Aggregates and experiment results used by the dashboard |
| `POST /predict` | Estimate, interval, SHAP factors and warnings |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"brand":"Hyundai","model":"Creta","vehicle_age":3,"km_driven":30000,
       "fuel_type":"Diesel","transmission_type":"Automatic","seller_type":"Dealer"}'
```

**Validation:**
- Out-of-range, malformed or missing required fields get `422` with per-field errors.
- Categories are matched case-insensitively.
- Unseen brands or models are accepted with a warning.
- Omitted specs are filled from the model's typical values; otherwise they're imputed inside the pipeline.
- Implausible odometer readings get the same rule used in training.
- CORS is restricted to the `ALLOWED_ORIGINS` env var.

## 15. Run locally

```bash
git clone https://github.com/0Adityasharma0/Car_Price_Prediction_Model.git
cd Car_Price_Prediction_Model
python -m venv .venv && source .venv/bin/activate      # Python 3.11-3.13
pip install -r requirements.txt

# (optional) retrain - ~25 min on 2 CPU cores; artifacts are already committed
python -m src.train && python -m src.baseline_original && python -m src.diagnostics && python -m src.report

# backend
uvicorn backend.app.main:app --reload --port 8000        # http://localhost:8000/docs

# frontend (new terminal)
cd frontend && cp .env.example .env && npm install && npm run dev   # http://localhost:5173
```

## 16. Tests

```bash
pytest                         # 39 tests: cleaning, leakage, encoders, inference, validation, API, CORS
cd frontend && npm test        # Vitest: formatting + estimator integration (mocked API)
python tests/e2e/run_e2e.py    # Playwright: real browser -> FastAPI -> model, writes screenshots
```

## Deployment

The backend goes to **Render** via `render.yaml` and the frontend to **Vercel** (root directory `frontend`, env var `VITE_API_URL`). Step-by-step instructions, environment variables and the CORS hookup are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

| | URL |
|---|---|
| Frontend | *to be added after the Vercel deploy* |
| Backend API | *to be added after the Render deploy* |

## 17. Limitations and future work

- The prices are historical scraped **asking** prices: not transaction prices, and not adjusted to today's market.
- The data has no condition, accident history, owner count, city, variant or colour, all of which move real prices.
- Singleton luxury brands (Ferrari, Rolls-Royce, Bentley) can't be learned. The API warns when inputs fall outside the training range.
- Age is used as given in the dataset. The scrape date isn't published, so a manufacturing year can't be converted reliably.
- **Future work:**
  - Fresher data with city and condition.
  - Monotonic constraints on age and km.
  - Monitoring for drift.
  - Conformalised quantile regression for per-car-adaptive intervals.

---
Built by **Aditya Sharma** - B.Tech CSE (AI/ML), Manipal University Jaipur.
