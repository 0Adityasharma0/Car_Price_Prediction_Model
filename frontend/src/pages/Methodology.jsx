import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { getAnalytics } from '../lib/api.js'
import { formatINR, num, pct } from '../lib/format.js'

const SECTIONS = [
  ['data', 'Dataset'], ['cleaning', 'Cleaning'], ['preprocessing', 'Preprocessing'], ['features', 'Feature engineering'],
  ['models', 'Models compared'], ['metrics', 'Metrics'], ['selection', 'Final model'], ['intervals', 'Price ranges'],
  ['explain', 'Explainability'], ['limits', 'Limitations'],
]

export default function Methodology() {
  const [a, setA] = useState(null)
  useEffect(() => { getAnalytics().then(setA).catch(() => {}) }, [])
  const t = a?.final.test
  const cv = a?.final.cv
  const iv = a?.final.interval
  return (
    <div className="container">
      <div className="page-head">
        <h1>Methodology</h1>
        <p>How the data was prepared, how the model was chosen and evaluated, and where it should not be trusted.</p>
      </div>
      <div className="method-layout" style={{ marginTop: 32 }}>
        <nav className="toc" aria-label="Sections">{SECTIONS.map(([id, l]) => <a key={id} href={`#${id}`}>{l}</a>)}</nav>
        <article className="prose">
          <h2 id="data" style={{ marginTop: 0 }}>Dataset</h2>
          <p>
            The model is trained on the <strong>CarDekho used-car dataset</strong> (<code>cardekho_dataset.csv</code>, {a ? num(a.overview.raw_rows) : '15,411'} rows),
            scraped listings from cardekho.com. Each row is one listing: brand, model, vehicle age in years, kilometres driven,
            seller type, fuel type, transmission, claimed fuel efficiency (kmpl), engine size (cc), max power (bhp), seats, and the
            listed <strong>selling price in rupees</strong> - the target. Prices reflect asking prices at scrape time, not completed sales.
          </p>

          <h2 id="cleaning">Cleaning</h2>
          <p>The raw file has no missing values, but an audit found records that are present yet wrong. Fixed, documented rules (not learned from the data, so they cannot leak test information) handle them:</p>
          <ul>
            <li><strong>{a?.cleaning.exact_duplicates_removed ?? 167} exact duplicates removed</strong> - the same ad scraped twice. Dropping them before the split also stops identical rows landing in both train and test.</li>
            <li><strong>{a?.cleaning.km_equal_to_price_set_missing ?? 22} odometer readings equal to the price</strong> (e.g. an Innova with "950,000 km" listed at ₹9.5 lakh) - a copy error; set to missing.</li>
            <li><strong>{a?.cleaning.km_implausible_set_missing ?? 12} readings above 75,000 km/year</strong> (e.g. 3.8 million km on a 5-year-old SUV) - set to missing rather than dropping the row, because the price is still valid.</li>
            <li><strong>Seats = 0</strong> set to missing; <strong>ISUZU / Isuzu</strong> merged; <code>car_name</code> dropped (it is exactly brand + model).</li>
          </ul>
          <p>
            <strong>Outliers were investigated, not deleted.</strong> IQR flags ~9% of prices as outliers, but they are genuine
            Mercedes S-Class, Porsche, Rolls-Royce and Ferrari listings. Removing them (as the original notebook did with a 1% cut)
            makes the test score look better while making the model useless for those cars. Instead the target is log-transformed
            and tree models are used, which are robust to extreme feature values.
          </p>

          <h2 id="preprocessing">Preprocessing</h2>
          <p>
            Data is split <strong>80/20, stratified on price deciles, seed 42</strong>, before anything is learned. All learned
            preprocessing sits inside one scikit-learn <code>Pipeline</code>, so during 5-fold CV it is refitted on each training fold
            and the deployed API runs exactly the same transformations:
          </p>
          <ul>
            <li>Numeric: median imputation (plus log-compression and standard scaling for the linear models only).</li>
            <li>Low-cardinality categoricals: one-hot encoding; brands with fewer than 20 training rows are grouped as "infrequent", and unseen categories at inference fall into that bucket.</li>
            <li><code>model</code> (120 levels) is <strong>kept</strong>, not dropped: it is target-encoded with scikit-learn's cross-fitted <code>TargetEncoder</code> (no row sees its own price), or passed natively to CatBoost, which uses ordered target statistics.</li>
            <li>Target: <code>log1p(price)</code> via <code>TransformedTargetRegressor</code>; predictions are mapped back with <code>expm1</code> and all metrics are computed in rupees.</li>
          </ul>
          <p>Multicollinearity check: engine and max power are correlated (VIF ≈ 6.5 and 4.6). This matters for interpreting linear coefficients, not for the tree models' predictions.</p>

          <h2 id="features">Feature engineering</h2>
          <p>
            Two features with a clear link to resale value were tested: <strong>km per year</strong> (usage intensity) and
            <strong> bhp per litre</strong> (specific output). An ablation on identical folds decided whether to keep them - see the
            table on the Analytics page. {a && (() => {
              const ab = a.feature_ablation
              const best = [...ab].sort((x, y) => x.RMSLE - y.RMSLE)[0]
              const withModel = ab.find((d) => d.features.startsWith('+ model ('))
              const final = ab.find((d) => d.features.includes('final'))
              const tiny = withModel && final && Math.abs(withModel.RMSLE - final.RMSLE) < 0.002
              return <>Adding the <strong>model identity</strong> gave the clearest gain (CV RMSLE {ab[0].RMSLE.toFixed(4)} → {withModel?.RMSLE.toFixed(4)}).
                {tiny ? <> The engineered ratios changed RMSLE by less than 0.002 on top of that ({withModel.RMSLE.toFixed(4)} → {final.RMSLE.toFixed(4)}), well inside fold-to-fold noise, so they have <strong>no meaningful effect</strong>. The selection rule picked <strong>{best.features}</strong>; the ratios are cheap and harmless, but they are not presented as an improvement.</> : <> The selected set was <strong>{best.features}</strong>.</>}</>
            })()}
          </p>

          <h2 id="models">Models compared</h2>
          <p>
            Thirteen configurations on identical folds: a median <strong>Dummy</strong> baseline; <strong>Linear, Ridge, Lasso, ElasticNet</strong>;
            <strong> Decision Tree, Random Forest, Extra Trees</strong>; <strong>Gradient Boosting, HistGradientBoosting, XGBoost</strong>; and
            <strong> CatBoost</strong> twice - with native categorical handling and with the same one-hot/target encoding as the others,
            to isolate the effect of the encoding. The two best families were tuned with RandomizedSearchCV (5-fold, scored on RMSLE,
            iteration count capped by a time budget) followed by a focused grid around the best point.
          </p>
          <p>
            Loss functions were compared on the leading family: squared error on log price, absolute error on log price, Huber (on a log target
            centred by a fixed constant, because its capped gradient cannot climb from 0 to log-prices near 13), and squared error on raw rupees,
            with an XGBoost cross-check. Squared error on raw rupees lets a handful of luxury cars dominate the fit; training on the log scale treats
            relative errors equally across the price range.
          </p>

          <h2 id="metrics">Metrics</h2>
          <ul>
            <li><strong>MAE</strong> - average absolute miss in rupees: "how far off is a typical estimate".</li>
            <li><strong>MSE / RMSE</strong> - squared errors; RMSE (in rupees) is dominated by the largest misses, which are almost always expensive cars.</li>
            <li><strong>RMSLE</strong> - RMSE on log(1+price), i.e. relative error. ₹50k off on a ₹3L car counts like ₹5L off on a ₹30L car. This is the <strong>primary selection metric</strong>, because a buyer of a Wagon R and a buyer of an Audi both care about percentage accuracy.</li>
            <li><strong>R²</strong> - share of variance explained; unitless, and inflated by the huge spread of prices, so never used alone.</li>
            <li><strong>MAPE / median APE</strong> - percentage errors. Safe here because the cheapest listing is ₹40,000 (no near-zero denominators).</li>
          </ul>

          <h2 id="selection">Final model</h2>
          {a ? (
            <>
              <p>
                <strong>{a.final.model}</strong>, chosen by lowest 5-fold CV RMSLE after tuning ({cv.RMSLE_mean.toFixed(4)} ± {cv.RMSLE_std.toFixed(4)}).
                The test set was used once, after every decision was made:
              </p>
              <div className="table-wrap" style={{ margin: '14px 0' }}>
                <table className="data">
                  <thead><tr><th>Held-out test (n={num(a.overview.listings - Math.round(a.overview.listings * 0.8))})</th><th className="num">Value</th></tr></thead>
                  <tbody>
                    <tr><td>MAE</td><td className="num">{formatINR(t.MAE)}</td></tr>
                    <tr><td>RMSE</td><td className="num">{formatINR(t.RMSE)}</td></tr>
                    <tr><td>RMSLE</td><td className="num">{t.RMSLE.toFixed(4)}</td></tr>
                    <tr><td>R²</td><td className="num">{t.R2.toFixed(4)}</td></tr>
                    <tr><td>MAPE · median APE</td><td className="num">{pct(t.MAPE)} · {pct(t.MdAPE)}</td></tr>
                    <tr><td>Estimates within ±10%</td><td className="num">{pct(t.Within10pct)}</td></tr>
                  </tbody>
                </table>
              </div>
              {a.diagnostics && (
                <p>
                  Why R² ({t.R2.toFixed(3)}) looks weaker than RMSLE: the dataset's single {a.diagnostics.largest_error.car} ({formatINR(a.diagnostics.largest_error.actual)})
                  fell in the test set with a brand never seen in training, and accounts for {a.diagnostics.largest_error.share_of_squared_error_pct.toFixed(0)}% of
                  all squared error. Without the {a.diagnostics.unseen_brand_rows} unseen-brand cars R² is <strong>{a.diagnostics.excluding_unseen_brands.R2.toFixed(3)}</strong>;
                  on log price it is {a.diagnostics.r2_log_scale.toFixed(3)}. Both numbers are reported rather than quietly removing the car.
                </p>
              )}
              <p>
                Hyperparameter tuning did not beat CatBoost's defaults by a meaningful margin; the gains over the original notebook come from keeping
                the model identity, cleaning the odometer errors and training on the full price range - not from tuning.
              </p>
              <p>
                Retransformation bias: converting a log-scale prediction back with <code>expm1</code> estimates the median, not the mean.
                A Duan smearing correction was tested on out-of-fold predictions and applied only if it improved both MAE and RMSE.
              </p>
            </>
          ) : <div className="skeleton" style={{ height: 200 }} />}

          <h2 id="intervals">Price ranges</h2>
          {iv && (
            <p>
              The range shown with each estimate is an <strong>{Math.round(iv.level * 100)}% split-conformal prediction interval</strong>. Out-of-fold
              log-residuals from cross-validation are split into four bands by predicted price, and the conformal quantile of the absolute
              residual in each band sets that band's width - so a ₹40-lakh car gets a wider range than a ₹4-lakh car if its errors are
              larger. On the untouched test set, <strong>{pct(iv.test_coverage_pct)}</strong> of actual prices fell inside their range
              (target {Math.round(iv.level * 100)}%; per band {iv.test_coverage_by_band_pct.map((c) => pct(c, 0)).join(', ')}). Median width is
              about {pct(iv.median_relative_width_pct, 0)} of the estimate. Quantile regression was also tried: its out-of-fold coverage was
              {' '}{pct(iv.quantile_regression_oof_coverage_pct)} for the same nominal level, so conformal was kept.
              This is a prediction interval for one car's price, not a confidence interval for a model parameter.
            </p>
          )}

          <h2 id="explain">Explainability</h2>
          <p>
            Global: permutation importance on the test set (how much RMSLE worsens when a column is shuffled) and mean absolute SHAP values.
            Local: every estimate returns exact TreeSHAP contributions computed by the model itself, shown as a percentage push up or down
            from the average car. These describe what the model learned from listings - associations, not causal effects of, say, changing
            a car's fuel type.
          </p>

          <h2 id="limits">Limitations</h2>
          <ul>
            <li>Historical scraped asking prices - not transaction prices, and not adjusted to today's market.</li>
            <li>No condition, accident history, number of owners, city, colour or variant/trim - all of which move real prices.</li>
            <li>Very rare cars (single Ferrari, Rolls-Royce, Bentley listings) cannot be learned; estimates for them are unreliable and the API warns when inputs are outside the training range.</li>
            <li>Age is given in years since manufacture as in the dataset; the scrape date isn't published, so there is no reliable way to convert a manufacturing year.</li>
            <li>Interval coverage is validated on average per price band, not guaranteed for every individual car.</li>
          </ul>
          <p style={{ marginTop: 24 }}><Link to="/estimate" className="btn btn-primary">Try the estimator</Link></p>
        </article>
      </div>
    </div>
  )
}
