# Audit of the original project (v1)

Audited 18 Dec 2026 from commit `ca3c16e` of `0Adityasharma0/Car_Price_Prediction_Model`.

## 1. Original architecture

| File | What it was | Finding |
|---|---|---|
| `Car_Price_Prediction.ipynb` | 0 bytes | Empty file - a broken upload. Removed. |
| `Car_Price_Prediction (1).ipynb` | The real notebook (80 cells) | Committed **without outputs**: no scores or charts visible on GitHub. Kept as `notebooks/Car_Price_Prediction_original.ipynb`. |
| `car_price_model.pkl` | joblib `Pipeline(ColumnTransformer → XGBRegressor)` | Loads fine, but trained on an 80% split that overlaps any new test set, depends on hard-coded brand grouping, and the notebook's ±8% "expected range" was attached to it. Superseded by `artifacts/model.joblib`. |
| `cardekho_dataset.csv` | 15,411 rows × 14 columns | Preserved unchanged in `data/` (SHA-256 recorded in `artifacts/model_metadata.json`). |
| `README.md` | 30 lines | Claimed "~16,000 rows" (actual 15,411), referenced a "main script" that didn't exist, no results, no `requirements.txt`. |

## 2. Original ML workflow

1. Drop `Unnamed: 0`, drop duplicates, drop `car_name` and `model`.
2. Group brands with < 50 rows as "Other".
3. Remove rows above the 99th percentile of price and km - **computed on the full dataset before splitting**.
4. log1p target; 80/20 random split.
5. `ColumnTransformer(OneHotEncoder, StandardScaler)` + Linear / Ridge / Lasso / Random Forest / XGBoost.
6. Metrics: MAE, RMSE, R² on rupees; 5-fold CV R² on log scale.
7. RandomizedSearchCV (15 iterations, 3-fold) on XGBoost only.
8. `predict_price()` printing "Expected range: price × 0.92 – price × 1.08".

## 3. Reproduced performance (executed the notebook end-to-end, 18 Dec 2026)

| Model | Train R² | Test R² | MAE | RMSE |
|---|---:|---:|---:|---:|
| XGBoost (tuned) | - | 0.9452 | ₹81,602 | ₹134,427 |
| XGBoost | 0.9751 | 0.9400 | ₹82,276 | ₹140,620 |
| Random Forest | 0.9893 | 0.9298 | ₹87,586 | ₹152,090 |
| Linear Regression | 0.8156 | 0.8265 | ₹122,195 | ₹239,069 |
| Lasso | 0.7739 | 0.7779 | ₹126,566 | ₹270,499 |

These numbers are **not comparable** to the new pipeline: the original test set had the most expensive 1% of cars removed.
`src/baseline_original.py` re-runs the original recipe on the new split for a fair comparison (see `RESULTS.md` §6).

## 4. Problems identified

**Data quality (not detected originally)**
- 167 exact duplicate rows (handled correctly in v1).
- **22 rows where `km_driven` is an exact copy of `selling_price`** (e.g. Toyota Innova, "950,000 km", ₹9.5 L).
- 12 more physically implausible odometer readings (> 75,000 km/year, up to 3.8 million km on a 5-year-old XUV500).
- `seats = 0` in 2 rows; brand label split `ISUZU` / `Isuzu`; model `MUX` under two brands.
- No missing values, so v1 had no imputation - but the deployed API must handle missing inputs.

**Methodology**
- Outlier thresholds (99th percentile) computed on the **full dataset before the split**: test-set information shaped the training data, and the hardest cars were removed from evaluation, inflating the reported R².
- Outlier removal was blind: the removed rows are genuine Mercedes S-Class, Porsche, Rolls-Royce and Ferrari listings, not errors.
- `model` (120 levels, the strongest identity signal) dropped "because one-hot would be too wide" - target encoding or native categorical handling solves that.
- Rare-brand grouping threshold also fitted on the full data.
- CV R² on log scale vs test R² on rupees - two different metrics presented side by side.
- Only R²/MAE/RMSE; no relative-error metric even though prices span ₹40k-₹3.95 Cr.
- Only XGBoost was tuned; the choice to tune it was made before seeing results.
- The `±8%` "expected range" was arbitrary. Measured on the original model: median error 9.6%, and only 42.8% of test cars fell inside ±8%.
- Retransformation bias of `expm1(prediction)` not considered.
- All five pipelines shared one `preprocessor` object (harmless here, fragile in general).
- The notebook's limitation "using `model` with target encoding could improve accuracy" was untested; it is tested now (ablation).

**Engineering**
- No training script, no inference module, no input validation, no metadata, no tests, no app, no deployment.

## 5. Improvements implemented

| Area | v2 |
|---|---|
| Structure | `data/`, `notebooks/`, `src/` (preprocessing, train, predict, explain, metrics, report), `backend/` (FastAPI), `frontend/` (React + Vite), `tests/`, `artifacts/`, `reports/`. |
| Cleaning | Fixed domain rules (not learned → no leakage): duplicates removed; copied/implausible odometer → missing; seats 0 → missing; label fixes. Luxury cars kept. |
| Leakage | Split first (stratified on price deciles). All imputation, encoding, scaling, infrequent-category thresholds and target encoding fitted inside the pipeline on training folds only. Test set scored once. |
| High-cardinality | `model` kept: cross-fitted `TargetEncoder` or CatBoost native categorical handling. Unseen categories handled. |
| Features | km/year and bhp/litre tested by ablation (effect within noise - reported as such). |
| Models | 13 configurations from a Dummy baseline to CatBoost, identical 5-fold CV. |
| Losses | Squared vs absolute vs Huber (centred log target) vs raw-rupee squared error, with an XGBoost cross-check. |
| Metrics | MAE, MSE, RMSE, RMSLE (primary), R², MAPE, median APE, % within ±10% - all in rupees after back-transform. |
| Tuning | Randomised search (time-budgeted) + focused grid on the top two models; params, CV scores and timings recorded. |
| Bias | Duan smearing evaluated on out-of-fold predictions; applied only if MAE and RMSE both improve. |
| Uncertainty | Split-conformal, Mondrian-by-price-band 80% intervals from OOF residuals; test coverage validated overall and per band; compared against quantile regression. |
| Explainability | Permutation importance, mean \|SHAP\|, per-prediction SHAP, residual diagnostics, error by price band / fuel / transmission / age / brand. |
| Serving | `artifacts/model.joblib` + `model_metadata.json` (schema, ranges, options, metrics, versions, data hash). FastAPI `/health /metadata /options /analytics /predict` with validation and scoped CORS. |
| Frontend | React + Vite app: landing, estimator with results + explanations, analytics dashboard, methodology. |
| Tests | pytest (preprocessing, inference, API, validation, CORS), vitest (formatting, estimator integration), Playwright browser E2E. |
| Deployment | `render.yaml` (API), `frontend/vercel.json`, env-var docs. |
