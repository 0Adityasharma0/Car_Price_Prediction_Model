import { useEffect, useState } from 'react'
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import { getAnalytics } from '../lib/api.js'
import { formatINR, num, pct, shortINR } from '../lib/format.js'
import { COLORS, ChartCard, Tip, axisProps, priceRows, priceTick } from '../components/ChartBits.jsx'

const grid = <CartesianGrid stroke={COLORS.grid} vertical={false} />
const cursor = { fill: 'rgba(255,255,255,0.04)' }

function HBar({ data, dataKey, nameKey, height = 300, fmt = priceTick, tip, highlight }) {
  return (
    <div className="chart-wrap" style={{ height }}>
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 4 }} barCategoryGap={4}>
          <CartesianGrid stroke={COLORS.grid} horizontal={false} />
          <XAxis type="number" {...axisProps} tickFormatter={fmt} />
          <YAxis type="category" dataKey={nameKey} {...axisProps} width={150} interval={0} />
          <Tooltip cursor={cursor} content={tip} />
          <Bar dataKey={dataKey} radius={[0, 4, 4, 0]} maxBarSize={18} isAnimationActive={false}>
            {data.map((d) => <Cell key={d[nameKey]} fill={highlight && highlight(d) ? COLORS.s2 : COLORS.s1} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function Overview({ a }) {
  const o = a.overview
  return (
    <>
      <div className="stats" style={{ marginBottom: 18 }}>
        <div className="stat"><div className="label">Listings</div><div className="value">{num(o.listings)}</div><div className="sub">{num(o.raw_rows)} raw rows, {a.cleaning.exact_duplicates_removed} duplicates removed</div></div>
        <div className="stat"><div className="label">Median price</div><div className="value">{formatINR(o.median_price)}</div><div className="sub">mean {formatINR(o.mean_price)} - right-skewed</div></div>
        <div className="stat"><div className="label">Price span</div><div className="value">{shortINR(o.min_price)}–{shortINR(o.max_price)}</div><div className="sub">almost three orders of magnitude</div></div>
        <div className="stat"><div className="label">Median age · km</div><div className="value">{o.median_age} y · {shortINR(o.median_km)}</div><div className="sub">{o.brands} brands, {o.models} models</div></div>
      </div>
      <div className="grid-2">
        <ChartCard title="Price distribution" sub="Listings per price bucket, log-spaced - why the model is trained on log(price).">
          <div className="chart-wrap">
            <ResponsiveContainer>
              <BarChart data={a.price_hist} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barCategoryGap={1}>
                {grid}
                <XAxis dataKey="lo" {...axisProps} tickFormatter={shortINR} interval={4} />
                <YAxis {...axisProps} width={44} />
                <Tooltip cursor={cursor} content={<Tip title={(d) => `${formatINR(d.lo)} – ${formatINR(d.hi)}`} rows={(d) => [['Listings', num(d.count)]]} />} />
                <Bar dataKey="count" fill={COLORS.s1} radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
        <ChartCard title="Data cleaning" sub="Fixed domain rules applied before the train/test split. Nothing was dropped for merely being expensive.">
          <table className="data" style={{ marginTop: 8 }}>
            <tbody>
              <tr><td>Exact duplicate listings removed</td><td className="num">{a.cleaning.exact_duplicates_removed}</td></tr>
              <tr><td>Odometer equal to price (copy error) → missing</td><td className="num">{a.cleaning.km_equal_to_price_set_missing}</td></tr>
              <tr><td>Odometer &gt; 75,000 km/year → missing</td><td className="num">{a.cleaning.km_implausible_set_missing}</td></tr>
              <tr><td>Seats = 0 → missing</td><td className="num">{a.cleaning.seats_zero_set_missing}</td></tr>
              <tr><td>Brand label fixes (ISUZU → Isuzu)</td><td className="num">{Object.values(a.cleaning.brand_labels_normalised).reduce((s, x) => s + x.rows, 0)}</td></tr>
              <tr><td>Missing values in the raw file</td><td className="num">0</td></tr>
            </tbody>
          </table>
          <p className="faint" style={{ fontSize: 12.5, marginTop: 12 }}>Missing values created by these rules are imputed inside the model pipeline, using medians learned from the training folds only.</p>
        </ChartCard>
      </div>
    </>
  )
}

function Market({ a }) {
  const brands = a.brands.slice(0, 18)
  return (
    <>
      <ChartCard title="Median price by brand" sub="Brands with at least 15 listings. Hover for listing counts.">
        <HBar data={brands} dataKey="median" nameKey="key" height={Math.max(320, brands.length * 24)} tip={<Tip rows={priceRows} />} />
      </ChartCard>
      <div className="grid-3" style={{ marginTop: 18 }}>
        {[['Fuel type', a.fuel], ['Transmission', a.transmission], ['Seller type', a.seller]].map(([t, d]) => (
          <ChartCard key={t} title={t} sub="Median price · listing count in tooltip">
            <div className="chart-wrap" style={{ height: 240 }}>
              <ResponsiveContainer>
                <BarChart data={d} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                  {grid}
                  <XAxis dataKey="key" {...axisProps} interval={0} tick={{ ...axisProps.tick, fontSize: 11 }} />
                  <YAxis {...axisProps} tickFormatter={priceTick} width={44} />
                  <Tooltip cursor={cursor} content={<Tip rows={priceRows} />} />
                  <Bar dataKey="median" fill={COLORS.s1} radius={[4, 4, 0, 0]} maxBarSize={44} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="faint" style={{ fontSize: 12 }}>{d.map((x) => `${x.key}: ${num(x.count)}`).join(' · ')}</p>
          </ChartCard>
        ))}
      </div>
      <div className="grid-2" style={{ marginTop: 18 }}>
        <ChartCard title="Vehicle age vs price" sub="Median with interquartile band (25th–75th percentile); ages with ≥20 listings.">
          <div className="legend"><span><i style={{ background: COLORS.s1 }} />Median</span><span><i style={{ background: 'rgba(51,140,237,.25)' }} />25th–75th percentile</span></div>
          <div className="chart-wrap">
            <ResponsiveContainer>
              <ComposedChart data={a.age_curve.map((d) => ({ ...d, band: [d.p25, d.p75] }))} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                {grid}
                <XAxis dataKey="age" {...axisProps} tickFormatter={(v) => `${v}y`} />
                <YAxis {...axisProps} tickFormatter={priceTick} width={44} />
                <Tooltip cursor={{ stroke: 'rgba(255,255,255,.2)' }} content={<Tip title={(d) => `${d.age} years old`} rows={(d) => [['Median', formatINR(d.median)], ['25th–75th', `${shortINR(d.p25)} – ${shortINR(d.p75)}`], ['Listings', num(d.count)]]} />} />
                <Area dataKey="band" stroke="none" fill={COLORS.s1} fillOpacity={0.18} />
                <Line dataKey="median" stroke={COLORS.s1} strokeWidth={2} dot={{ r: 3, fill: COLORS.s1, strokeWidth: 0 }} activeDot={{ r: 5 }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
        <ChartCard title="Kilometres driven vs price" sub="Median price per odometer bucket. Km and age are correlated, so this mixes both effects.">
          <div className="chart-wrap">
            <ResponsiveContainer>
              <BarChart data={a.km_curve} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                {grid}
                <XAxis dataKey="bin" {...axisProps} interval={0} tick={{ ...axisProps.tick, fontSize: 11 }} />
                <YAxis {...axisProps} tickFormatter={priceTick} width={44} />
                <Tooltip cursor={cursor} content={<Tip title={(d) => `${d.bin} km`} rows={priceRows} />} />
                <Bar dataKey="median" fill={COLORS.s1} radius={[4, 4, 0, 0]} maxBarSize={40} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>
      <div className="grid-2" style={{ marginTop: 18 }}>
        <ChartCard title="Fuel efficiency vs price" sub="Median price by claimed mileage (kmpl). Efficient cars are mostly small, cheaper cars - not a causal effect.">
          <div className="chart-wrap">
            <ResponsiveContainer>
              <BarChart data={a.mileage_curve} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                {grid}
                <XAxis dataKey="bin" {...axisProps} />
                <YAxis {...axisProps} tickFormatter={priceTick} width={44} />
                <Tooltip cursor={cursor} content={<Tip title={(d) => `${d.bin} kmpl`} rows={priceRows} />} />
                <Bar dataKey="median" fill={COLORS.s1} radius={[4, 4, 0, 0]} maxBarSize={44} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
        <ChartCard title="Error by price band" sub="Median absolute % error of the final model on the held-out test set.">
          <div className="chart-wrap">
            <ResponsiveContainer>
              <BarChart data={a.error_by_price_band} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                {grid}
                <XAxis dataKey="band" {...axisProps} />
                <YAxis {...axisProps} tickFormatter={(v) => `${v}%`} width={40} />
                <Tooltip cursor={cursor} content={<Tip title={(d) => `Listed ${d.band}`} rows={(d) => [['Median error', pct(d.MdAPE)], ['Test cars', num(d.n)]]} />} />
                <Bar dataKey="MdAPE" fill={COLORS.s1} radius={[4, 4, 0, 0]} maxBarSize={44} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>
    </>
  )
}

function ModelTab({ a }) {
  const final = a.final.model
  const comp = [...a.model_comparison].sort((x, y) => x.RMSLE - y.RMSLE)
  const plot = comp.filter((d) => !d.model.startsWith('Dummy'))
  const perm = a.permutation_importance.filter((d) => d.importance > 0.0005)
  return (
    <>
      <div className="stats" style={{ marginBottom: 18 }}>
        <div className="stat"><div className="label">Final model</div><div className="value" style={{ fontSize: 20 }}>{final}</div><div className="sub">tuned, log target</div></div>
        <div className="stat"><div className="label">Test MAE</div><div className="value">{formatINR(a.final.test.MAE)}</div><div className="sub">RMSE {formatINR(a.final.test.RMSE)}</div></div>
        <div className="stat"><div className="label">Test RMSLE</div><div className="value">{a.final.test.RMSLE.toFixed(3)}</div><div className="sub">CV {a.final.cv.RMSLE_mean.toFixed(3)} ± {a.final.cv.RMSLE_std.toFixed(3)}</div></div>
        <div className="stat"><div className="label">Median % error</div><div className="value">{pct(a.final.test.MdAPE)}</div><div className="sub">MAPE {pct(a.final.test.MAPE)}</div></div>
      </div>
      {a.diagnostics && (
        <div className="notice info" style={{ marginTop: 0 }}>
          <span>
            <b style={{ color: 'var(--text)' }}>Why test R² is {a.final.test.R2.toFixed(2)} while RMSLE is {a.final.test.RMSLE.toFixed(3)}:</b>{' '}
            the dataset's only {a.diagnostics.largest_error.car} ({formatINR(a.diagnostics.largest_error.actual)}) landed in the test set, so its brand
            was never seen in training. It was estimated at {formatINR(a.diagnostics.largest_error.predicted)} and alone accounts for{' '}
            {a.diagnostics.largest_error.share_of_squared_error_pct.toFixed(0)}% of the test set's squared error. Excluding the {a.diagnostics.unseen_brand_rows} unseen-brand
            cars, R² is {a.diagnostics.excluding_unseen_brands.R2.toFixed(3)}; on the log scale it is {a.diagnostics.r2_log_scale.toFixed(3)}. Relative metrics barely move - which is why RMSLE is the selection metric.
          </span>
        </div>
      )}
      {a.diagnostics?.original_recipe && (
        <ChartCard title="Original notebook vs this pipeline" sub="The original recipe (brand only, top-1% removed before splitting, XGBoost) retrained on the same training split and scored on the same test cars.">
          <div className="table-wrap" style={{ marginTop: 8 }}>
            <table className="data">
              <thead><tr><th>Setup</th><th className="num">MAE</th><th className="num">RMSE</th><th className="num">RMSLE</th><th className="num">R²</th><th className="num">MdAPE</th></tr></thead>
              <tbody>
                {[['Original recipe · full test set', a.diagnostics.original_recipe.test_full],
                  ['Original recipe · top 1% removed (as originally reported)', a.diagnostics.original_recipe.test_top1pct_removed],
                  [`${final} · full test set`, a.final.test, true],
                  [`${final} · top 1% removed`, a.diagnostics.top1pct_removed_subset, true]].map(([k, m, hl]) => (
                  <tr key={k} className={hl ? 'hl' : ''}><td>{k}</td><td className="num">{num(m.MAE)}</td><td className="num">{num(m.RMSE)}</td>
                    <td className="num">{m.RMSLE.toFixed(4)}</td><td className="num">{m.R2.toFixed(3)}</td><td className="num">{pct(m.MdAPE)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </ChartCard>
      )}
      <div className="grid-2">
        <ChartCard title="Model comparison - 5-fold CV RMSLE" sub="Lower is better. Untuned defaults, identical folds. Dummy baseline (0.69) omitted from the axis.">
          <HBar data={plot} dataKey="RMSLE" nameKey="model" height={400} fmt={(v) => v.toFixed(2)}
            tip={<Tip rows={(d) => [['RMSLE', d.RMSLE.toFixed(4)], ['± std', d.RMSLE_std.toFixed(4)], ['MAE', formatINR(d.MAE)], ['R²', d.R2.toFixed(3)], ['Fit time', `${d.fit_seconds.toFixed(1)}s`]]} />}
            highlight={(d) => d.model === final} />
        </ChartCard>
        <ChartCard title="Permutation importance (test set)" sub="How much RMSLE worsens when a feature's values are shuffled. Association, not causation.">
          <HBar data={perm} dataKey="importance" nameKey="label" height={400} fmt={(v) => v.toFixed(2)}
            tip={<Tip rows={(d) => [['Δ RMSLE', d.importance.toFixed(4)], ['± std', d.std.toFixed(4)]]} />} />
        </ChartCard>
      </div>
      {a.shap_importance.length > 0 && (
        <ChartCard title="Mean |SHAP| contribution" sub="Average absolute effect on log-price across 1,500 test cars (0.10 ≈ a 10% swing)." className="">
          <div style={{ marginTop: 18 }} />
          <HBar data={a.shap_importance} dataKey="value" nameKey="label" height={320} fmt={(v) => v.toFixed(2)}
            tip={<Tip rows={(d) => [['Mean |SHAP|', d.value.toFixed(4)]]} />} />
        </ChartCard>
      )}
      <ChartCard title="Full comparison table" sub="All metrics are 5-fold CV means on the training set, computed in rupees after converting predictions back from log scale." className="">
        <div className="table-wrap" style={{ marginTop: 12 }}>
          <table className="data">
            <thead><tr><th>Model</th><th className="num">RMSLE</th><th className="num">MAE</th><th className="num">RMSE</th><th className="num">R²</th><th className="num">MdAPE</th><th className="num">Fit (s)</th></tr></thead>
            <tbody>
              {comp.map((d) => (
                <tr key={d.model} className={d.model === final ? 'hl' : ''}>
                  <td>{d.model}{d.model === final && <span className="badge">selected</span>}</td>
                  <td className="num">{d.RMSLE.toFixed(4)}</td><td className="num">{num(d.MAE)}</td><td className="num">{num(d.RMSE)}</td>
                  <td className="num">{d.R2.toFixed(3)}</td><td className="num">{pct(d.MdAPE)}</td><td className="num">{d.fit_seconds.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ChartCard>
      <div className="grid-2" style={{ marginTop: 18 }}>
        <ChartCard title="After tuning (CV)" sub="Randomised search, then a focused grid around the best point.">
          <table className="data" style={{ marginTop: 8 }}>
            <thead><tr><th>Model</th><th className="num">RMSLE</th><th className="num">MAE</th><th className="num">MdAPE</th></tr></thead>
            <tbody>{a.tuned.map((d) => <tr key={d.model} className={d.model === final ? 'hl' : ''}><td>{d.model}</td><td className="num">{d.RMSLE.toFixed(4)}</td><td className="num">{num(d.MAE)}</td><td className="num">{pct(d.MdAPE)}</td></tr>)}</tbody>
          </table>
        </ChartCard>
        <ChartCard title="Loss function & target experiments (CV)" sub={`Run on ${final.split(' (')[0]}.`}>
          <table className="data" style={{ marginTop: 8 }}>
            <thead><tr><th>Objective</th><th className="num">RMSLE</th><th className="num">MAE</th></tr></thead>
            <tbody>{a.loss_comparison.map((d) => <tr key={d.objective}><td>{d.objective}</td><td className="num">{d.RMSLE.toFixed(4)}</td><td className="num">{num(d.MAE)}</td></tr>)}</tbody>
          </table>
          {a.loss_comparison.some((d) => d.objective.includes('Huber')) && (
            <p className="faint" style={{ fontSize: 12, marginTop: 10 }}>
              Huber's gradient is capped, so it cannot climb from a starting prediction of 0 to log-prices near 13. Huber runs therefore
              use a log target centred by a fixed constant (13), chosen a priori rather than learned. The XGBoost rows are an independent cross-check.
            </p>
          )}
        </ChartCard>
      </div>
      <ChartCard title="Feature engineering ablation (CV)" sub="Same model, different feature sets. Engineered features were kept only if they improved CV RMSLE." className="">
        <table className="data" style={{ marginTop: 12 }}>
          <thead><tr><th>Feature set</th><th className="num">RMSLE</th><th className="num">MAE</th></tr></thead>
          <tbody>{a.feature_ablation.map((d) => <tr key={d.features}><td>{d.features}</td><td className="num">{d.RMSLE.toFixed(4)}</td><td className="num">{num(d.MAE)}</td></tr>)}</tbody>
        </table>
      </ChartCard>
    </>
  )
}

const TABS = [['market', 'Market data'], ['model', 'Model performance'], ['overview', 'Dataset']]

export default function Analytics() {
  const [a, setA] = useState(null)
  const [err, setErr] = useState(null)
  const [tab, setTab] = useState('market')
  useEffect(() => { getAnalytics().then(setA).catch((e) => setErr(e.message)) }, [])
  return (
    <div className="container" style={{ paddingBottom: 80 }}>
      <div className="page-head">
        <h1>Analytics</h1>
        <p>Every number here is computed from the dataset or from the recorded training experiments (generated by <code style={{ fontSize: 13 }}>src/train.py</code>{a ? `, ${a.generated_at.slice(0, 10)}` : ''}).</p>
      </div>
      <div className="tabs" role="tablist" style={{ marginTop: 20 }}>
        {TABS.map(([k, l]) => <button key={k} role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>{l}</button>)}
      </div>
      {err && <div className="notice error">{err}</div>}
      {!a && !err && <div className="skeleton" style={{ height: 400 }} />}
      {a && <div className="fade-in" key={tab} style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        {tab === 'overview' && <Overview a={a} />}
        {tab === 'market' && <Market a={a} />}
        {tab === 'model' && <ModelTab a={a} />}
      </div>}
    </div>
  )
}
