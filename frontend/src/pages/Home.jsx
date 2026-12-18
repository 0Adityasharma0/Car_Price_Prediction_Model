import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Area, AreaChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { getAnalytics } from '../lib/api.js'
import { formatINR, num, pct } from '../lib/format.js'
import { IconArrow, IconGauge, IconLayers, IconRange, IconSpark } from '../components/Icons.jsx'
import { COLORS, Tip, axisProps, priceTick } from '../components/ChartBits.jsx'

function HeroVisual({ a }) {
  if (!a) return <div className="hero-visual"><div className="skeleton" style={{ height: 300 }} /></div>
  const t = a.final.test
  return (
    <div className="hero-visual fade-in">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 12 }}>
        <div>
          <div className="price-label">Depreciation in the data</div>
          <h3 style={{ fontSize: 18, marginTop: 6 }}>Median listing price by vehicle age</h3>
        </div>
      </div>
      <div style={{ height: 210, marginTop: 14, marginLeft: -10 }}>
        <ResponsiveContainer>
          <AreaChart data={a.age_curve} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
            <defs>
              <linearGradient id="heroFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={COLORS.s1} stopOpacity={0.45} />
                <stop offset="100%" stopColor={COLORS.s1} stopOpacity={0} />
              </linearGradient>
            </defs>
            <XAxis dataKey="age" {...axisProps} tickFormatter={(v) => `${v}y`} />
            <YAxis {...axisProps} tickFormatter={priceTick} width={44} />
            <Tooltip cursor={{ stroke: 'rgba(255,255,255,.2)' }} content={<Tip title={(d) => `${d.age} year${d.age === 1 ? '' : 's'} old`} rows={(d) => [['Median price', formatINR(d.median)], ['Listings', num(d.count)]]} />} />
            <Area type="monotone" dataKey="median" stroke={COLORS.s1} strokeWidth={2} fill="url(#heroFill)" />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="grid-2" style={{ marginTop: 16, gap: 12 }}>
        <div className="stat" style={{ background: 'var(--bg-2)' }}>
          <div className="label">Typical error</div>
          <div className="value">{pct(t.MdAPE)}</div>
          <div className="sub">median, held-out test set</div>
        </div>
        <div className="stat" style={{ background: 'var(--bg-2)' }}>
          <div className="label">Range coverage</div>
          <div className="value">{pct(a.final.interval.test_coverage_pct)}</div>
          <div className="sub">of test cars inside the {Math.round(a.final.interval.level * 100)}% range</div>
        </div>
      </div>
    </div>
  )
}

const FEATURES = [
  { icon: <IconGauge />, title: 'Point estimate in rupees', body: 'A tuned gradient-boosted model trained on log-price, selected from 13 candidates with 5-fold cross-validation.' },
  { icon: <IconRange />, title: 'A range you can trust', body: 'Conformal prediction intervals whose coverage was checked on cars the model never saw - not a fixed ±10% guess.' },
  { icon: <IconSpark />, title: 'Why this price', body: 'Exact per-prediction SHAP contributions show which details pushed the estimate up or down.' },
  { icon: <IconLayers />, title: 'Leakage-safe pipeline', body: 'Imputation, encoding and scaling live inside one scikit-learn pipeline, fitted on training folds only.' },
]

export default function Home() {
  const [a, setA] = useState(null)
  useEffect(() => { getAnalytics().then(setA).catch(() => {}) }, [])
  const o = a?.overview
  return (
    <>
      <section className="hero">
        <div className="container hero-grid">
          <div>
            <span className="eyebrow"><span className="dot" /> Model v{a?.model_version || '2'} · trained on {o ? num(o.listings) : '15k'} real listings</span>
            <h1>Know what a used car is <span className="grad">really worth.</span></h1>
            <p className="lead">
              AutoValuate estimates the resale price of a used car in India from its brand, model, age, usage and
              specifications - with a validated price range and a clear breakdown of what drives the number.
            </p>
            <div className="hero-actions">
              <Link to="/estimate" className="btn btn-primary">Estimate your car <IconArrow /></Link>
              <Link to="/methodology" className="btn btn-ghost">How it works</Link>
            </div>
          </div>
          <HeroVisual a={a} />
        </div>
      </section>

      <section className="container">
        <div className="stats">
          <div className="stat"><div className="label">Listings analysed</div><div className="value">{o ? num(o.listings) : '—'}</div><div className="sub">after removing {a ? a.cleaning.exact_duplicates_removed : '—'} duplicates</div></div>
          <div className="stat"><div className="label">Brands · models</div><div className="value">{o ? `${o.brands} · ${o.models}` : '—'}</div><div className="sub">Maruti to Rolls-Royce</div></div>
          <div className="stat"><div className="label">Test R²</div><div className="value">{a?.diagnostics ? a.diagnostics.excluding_unseen_brands.R2.toFixed(3) : '—'}</div><div className="sub">{a?.diagnostics ? `excl. ${a.diagnostics.unseen_brand_rows} cars of unseen brands (${a.final.test.R2.toFixed(2)} incl.)` : ''}</div></div>
          <div className="stat"><div className="label">Within ±10%</div><div className="value">{a ? pct(a.final.test.Within10pct, 0) : '—'}</div><div className="sub">of held-out estimates</div></div>
        </div>
      </section>

      <section className="section container">
        <div className="section-head">
          <span className="kicker">What you get</span>
          <h2>More than a single number</h2>
          <p>Every estimate comes with its uncertainty and its reasons, so you can judge it instead of taking it on faith.</p>
        </div>
        <div className="grid-2" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))' }}>
          {FEATURES.map((f) => (
            <div className="card feature-card" key={f.title}>
              <div className="icon">{f.icon}</div>
              <h3>{f.title}</h3>
              <p>{f.body}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="section container" style={{ paddingTop: 16 }}>
        <div className="card" style={{ padding: 32 }}>
          <div className="section-head" style={{ marginBottom: 32 }}>
            <span className="kicker">How it works</span>
            <h2>From listing data to a calibrated estimate</h2>
          </div>
          <div className="steps">
            <div className="step"><h4>Clean & audit</h4><p>Duplicates removed; impossible odometer readings and zero-seat records treated as missing, not silently trusted.</p></div>
            <div className="step"><h4>Compare 13 models</h4><p>From a median baseline to CatBoost, all on identical 5-fold splits with rupee-scale and relative metrics.</p></div>
            <div className="step"><h4>Tune & calibrate</h4><p>Randomised then focused search; conformal intervals fitted on out-of-fold residuals per price band.</p></div>
            <div className="step"><h4>Explain</h4><p>Permutation importance globally, SHAP for each estimate, error analysis by segment.</p></div>
          </div>
          <div style={{ marginTop: 32, display: 'flex', gap: 12, flexWrap: 'wrap' }}>
            <Link to="/analytics" className="btn btn-ghost">Explore the analytics</Link>
            <Link to="/estimate" className="btn btn-primary">Try the estimator <IconArrow /></Link>
          </div>
        </div>
      </section>
    </>
  )
}
