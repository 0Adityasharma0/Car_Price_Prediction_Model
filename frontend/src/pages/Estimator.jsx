import { useEffect, useMemo, useState } from 'react'
import { getOptions, predict } from '../lib/api.js'
import { formatINR, num } from '../lib/format.js'
import { IconAlert, IconCar, IconInfo } from '../components/Icons.jsx'

const DEFAULTS = { vehicle_age: 5, km_driven: 50000, seller_type: 'Individual' }
const SPEC_FIELDS = [
  { key: 'mileage', label: 'Fuel efficiency', unit: 'kmpl', step: '0.1' },
  { key: 'engine', label: 'Engine', unit: 'cc', step: '1' },
  { key: 'max_power', label: 'Max power', unit: 'bhp', step: '0.1' },
  { key: 'seats', label: 'Seats', unit: '', step: '1' },
]

function Segmented({ value, options, onChange, label, available }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button type="button" key={o} aria-pressed={value === o} onClick={() => onChange(o)}
          title={available && !available.includes(o) ? 'Not common for this model' : undefined}
          style={available && !available.includes(o) && value !== o ? { opacity: 0.55 } : undefined}>
          {o}
        </button>
      ))}
    </div>
  )
}

function validate(form, schema) {
  const errs = {}
  for (const [k, spec] of Object.entries(schema)) {
    const v = form[k]
    const empty = v === '' || v == null
    if (empty) { if (spec.required) errs[k] = 'Required'; continue }
    if (spec.type === 'number' || spec.type === 'integer') {
      const x = Number(v)
      if (!Number.isFinite(x)) errs[k] = 'Enter a number'
      else if (spec.type === 'integer' && !Number.isInteger(x)) errs[k] = 'Whole number'
      else if (x < spec.min || x > spec.max) errs[k] = `${num(spec.min)} - ${num(spec.max)}`
    }
  }
  return errs
}

function toPayload(form) {
  const out = {}
  for (const [k, v] of Object.entries(form)) {
    if (v === '' || v == null) continue
    out[k] = ['brand', 'model', 'fuel_type', 'transmission_type', 'seller_type'].includes(k) ? v : Number(v)
  }
  return out
}

function Result({ res, form }) {
  const { interval: iv, factors } = res
  const pos = Math.min(1, Math.max(0, (Math.log(res.price_exact) - Math.log(iv.low)) / (Math.log(iv.high) - Math.log(iv.low))))
  const maxEff = Math.max(...factors.map((f) => Math.abs(f.log_contribution)), 0.01)
  const fmtVal = (f) => {
    if (f.value == null) return 'imputed'
    if (typeof f.value === 'string') return f.value
    const units = { vehicle_age: ' yrs', km_driven: ' km', mileage: ' kmpl', engine: ' cc', max_power: ' bhp', km_per_year: ' km/yr', bhp_per_litre: ' bhp/L' }
    return `${num(f.value, f.value % 1 && f.feature !== 'km_per_year' ? 1 : 0)}${units[f.feature] || ''}`
  }
  return (
    <div className="card result fade-in" aria-live="polite">
      <div className="price-label">Estimated resale price</div>
      <div className="price" data-testid="price">{formatINR(res.price)}</div>
      <div className="price-exact">{formatINR(res.price, { compact: false })} · point estimate (median of the model)</div>

      <div className="range">
        <div className="range-head">
          <span><b style={{ color: 'var(--text)' }}>{Math.round(iv.level * 100)}% prediction range</b></span>
          <span>validated coverage on held-out cars: {iv.validated_test_coverage.toFixed(0)}%</span>
        </div>
        <div className="range-track">
          <div className="range-fill" style={{ left: '0%', right: '0%' }} />
          <div className="range-point" style={{ left: `${pos * 100}%` }} />
        </div>
        <div className="range-ends"><span>{formatINR(iv.low)}</span><span>{formatINR(iv.high)}</span></div>
        <p className="faint" style={{ fontSize: 12, marginTop: 10 }}>
          For cars like this, about {Math.round(iv.level * 100)} in 100 held-out listings fell within their range. This is a prediction
          interval for one car's price, not a confidence interval for the model's average.
        </p>
      </div>

      <div className="chips">
        {[form.brand, form.model, `${form.vehicle_age} yrs`, `${num(form.km_driven)} km`, form.fuel_type, form.transmission_type, form.seller_type]
          .filter(Boolean).map((c) => <span className="chip" key={c}>{c}</span>)}
      </div>

      {factors.length > 0 && (
        <div className="factors">
          <h3 style={{ fontSize: 15 }}>What moved this estimate</h3>
          <p className="card-sub" style={{ marginBottom: 10 }}>
            SHAP contributions vs. the model's average car ({formatINR(res.baseline_price)}). Associations learned from listings, not causes.
          </p>
          {factors.map((f) => (
            <div className="factor" key={f.feature}>
              <div className="factor-name">{f.label}<small>{fmtVal(f)}</small></div>
              <div className="factor-bar" aria-hidden="true">
                <i className={f.direction} style={{ width: `${(Math.abs(f.log_contribution) / maxEff) * 50}%` }} />
              </div>
              <div className={`factor-val ${f.direction}`}>{f.direction === 'up' ? '▲' : '▼'} {Math.abs(f.effect_pct).toFixed(0)}%</div>
            </div>
          ))}
        </div>
      )}

      {res.warnings.map((w) => (
        <div className="notice warn" key={w}><IconAlert /><span>{w}</span></div>
      ))}
      <div className="notice info"><IconInfo /><span>
        This is a statistical estimate from historical CarDekho listings ({res.model_name}, v{res.model_version}). It is not a valuation,
        offer or guaranteed market price - condition, service history, location and current demand are not in the data.
      </span></div>
    </div>
  )
}

export default function Estimator() {
  const [opts, setOpts] = useState(null)
  const [loadErr, setLoadErr] = useState(null)
  const [form, setForm] = useState(null)
  const [errors, setErrors] = useState({})
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [apiErr, setApiErr] = useState(null)
  const [adv, setAdv] = useState(false)

  const load = () => {
    setLoadErr(null)
    getOptions().then((o) => {
      setOpts(o)
      const brand = Object.entries(o.brands).sort((a, b) => b[1].count - a[1].count)[0][0]
      setForm(applyModel({ ...DEFAULTS, brand }, o, brand, null))
    }).catch((e) => setLoadErr(e.message || 'Could not reach the prediction service'))
  }
  useEffect(load, [])

  const brands = useMemo(() => (opts ? Object.entries(opts.brands).sort((a, b) => a[0].localeCompare(b[0])) : []), [opts])
  const models = useMemo(() => {
    if (!opts || !form?.brand) return []
    return Object.entries(opts.brands[form.brand].models).sort((a, b) => b[1].count - a[1].count)
  }, [opts, form?.brand])
  const modelInfo = form?.model ? opts?.brands[form.brand]?.models[form.model] : null

  function applyModel(f, o, brand, model) {
    const ms = Object.entries(o.brands[brand].models).sort((a, b) => b[1].count - a[1].count)
    const m = model || ms[0][0]
    const info = o.brands[brand].models[m]
    const t = info.typical
    return {
      ...f, brand, model: m,
      fuel_type: info.fuel_types.includes(f.fuel_type) ? f.fuel_type : info.fuel_types[0],
      transmission_type: info.transmissions.includes(f.transmission_type) ? f.transmission_type : info.transmissions[0],
      mileage: t.mileage ?? '', engine: t.engine ?? '', max_power: t.max_power ?? '', seats: t.seats ?? '',
    }
  }

  const set = (k) => (e) => {
    const v = e?.target ? e.target.value : e
    setForm((f) => ({ ...f, [k]: v }))
    setErrors((er) => ({ ...er, [k]: undefined }))
  }

  async function onSubmit(e) {
    e.preventDefault()
    const errs = validate(form, opts.input_schema)
    setErrors(errs)
    if (Object.keys(errs).length) { if (SPEC_FIELDS.some((s) => errs[s.key])) setAdv(true); return }
    setBusy(true); setApiErr(null)
    try {
      setRes(await predict(toPayload(form)))
    } catch (err) {
      if (err.errors?.length) setErrors(Object.fromEntries(err.errors.map((x) => [x.field, x.message])))
      setApiErr(err.name === 'AbortError' ? 'The prediction service took too long to respond. Please try again.' : err.message)
    } finally { setBusy(false) }
  }

  if (loadErr) return (
    <div className="container page-head" style={{ paddingBottom: 80 }}>
      <h1>Car price estimator</h1>
      <div className="notice error" style={{ maxWidth: 640 }}><IconAlert /><span>
        Couldn't reach the prediction service ({loadErr}). If it was idle it may take up to a minute to wake up.
      </span></div>
      <button className="btn btn-primary" style={{ marginTop: 16 }} onClick={load}>Retry</button>
    </div>
  )

  const sch = opts?.input_schema
  return (
    <div className="container">
      <div className="page-head">
        <h1>Estimate your car</h1>
        <p>Pick the car and how it's been used. Specifications are pre-filled with typical values for the model - adjust them if yours differs.</p>
      </div>
      <div className="est-layout" style={{ marginTop: 24 }}>
        <form className="card" onSubmit={onSubmit} noValidate aria-busy={!form}>
          {!form ? (
            <div>
              <p className="muted" style={{ marginBottom: 14 }}>Connecting to the prediction service… (a sleeping free-tier server can take up to a minute)</p>
              {[...Array(6)].map((_, i) => <div key={i} className="skeleton" style={{ height: 44, marginBottom: 14 }} />)}
            </div>
          ) : (
            <>
              <div className="form-section">
                <div className="form-section-title">Vehicle</div>
                <div className="fields">
                  <div className="field">
                    <label htmlFor="brand">Brand</label>
                    <select id="brand" className="select" value={form.brand}
                      onChange={(e) => { setForm((f) => applyModel(f, opts, e.target.value, null)); setRes(null) }}>
                      {brands.map(([b, info]) => <option key={b} value={b}>{b} ({info.count})</option>)}
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="model">Model</label>
                    <select id="model" className="select" value={form.model}
                      onChange={(e) => setForm((f) => applyModel(f, opts, f.brand, e.target.value))}>
                      {models.map(([m, info]) => <option key={m} value={m}>{m} ({info.count})</option>)}
                    </select>
                  </div>
                  <div className="field full">
                    <label>Fuel type</label>
                    <Segmented label="Fuel type" value={form.fuel_type} options={sch.fuel_type.allowed} onChange={set('fuel_type')} available={modelInfo?.fuel_types} />
                  </div>
                  <div className="field">
                    <label>Transmission</label>
                    <Segmented label="Transmission" value={form.transmission_type} options={sch.transmission_type.allowed} onChange={set('transmission_type')} available={modelInfo?.transmissions} />
                  </div>
                  <div className="field">
                    <label htmlFor="seller">Seller</label>
                    <select id="seller" className="select" value={form.seller_type} onChange={set('seller_type')}>
                      {sch.seller_type.allowed.map((s) => <option key={s}>{s}</option>)}
                    </select>
                  </div>
                </div>
              </div>

              <div className="form-section">
                <div className="form-section-title">Age & usage</div>
                <div className="fields">
                  <div className="field full">
                    <label htmlFor="age">Vehicle age <span className="hint">years since manufacture</span></label>
                    <div className="range-row">
                      <input type="range" min="0" max="20" value={Math.min(form.vehicle_age, 20)} onChange={set('vehicle_age')} aria-label="Vehicle age slider" />
                      <input id="age" className={`input ${errors.vehicle_age ? 'invalid' : ''}`} type="number" inputMode="numeric" min={sch.vehicle_age.min} max={sch.vehicle_age.max} value={form.vehicle_age} onChange={set('vehicle_age')} />
                    </div>
                    {errors.vehicle_age && <span className="field-error">{errors.vehicle_age}</span>}
                  </div>
                  <div className="field full">
                    <label htmlFor="km">Kilometres driven <span className="hint">{form.km_driven !== '' && form.vehicle_age > 0 ? `≈ ${num(form.km_driven / Math.max(form.vehicle_age, 1))} km/year` : ''}</span></label>
                    <div className="range-row">
                      <input type="range" min="0" max="250000" step="1000" value={Math.min(form.km_driven || 0, 250000)} onChange={set('km_driven')} aria-label="Kilometres slider" />
                      <input id="km" className={`input ${errors.km_driven ? 'invalid' : ''}`} type="number" inputMode="numeric" style={{ width: 120 }} value={form.km_driven} onChange={set('km_driven')} />
                    </div>
                    {errors.km_driven && <span className="field-error">{errors.km_driven}</span>}
                  </div>
                </div>
              </div>

              <div className="form-section">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <div className="form-section-title" style={{ margin: 0 }}>Specifications</div>
                  <button type="button" className="adv-toggle" onClick={() => setAdv((a) => !a)} aria-expanded={adv}>{adv ? 'Hide' : 'Edit'}</button>
                </div>
                {!adv ? (
                  <p className="faint" style={{ fontSize: 13, marginTop: 10 }}>
                    {SPEC_FIELDS.map((s) => `${form[s.key] === '' ? '—' : num(form[s.key], s.key === 'mileage' || s.key === 'max_power' ? 1 : 0)}${s.unit ? ' ' + s.unit : ' seats'}`).join(' · ')}
                    <span style={{ display: 'block', marginTop: 4 }}>Typical for {form.model}. Leave blank to let the model impute.</span>
                  </p>
                ) : (
                  <div className="fields" style={{ marginTop: 14 }}>
                    {SPEC_FIELDS.map((s) => (
                      <div className="field" key={s.key}>
                        <label htmlFor={s.key}>{s.label} <span className="hint">{s.unit}</span></label>
                        <input id={s.key} className={`input ${errors[s.key] ? 'invalid' : ''}`} type="number" step={s.step} value={form[s.key]} onChange={set(s.key)} placeholder="optional" />
                        {errors[s.key] && <span className="field-error">{errors[s.key]}</span>}
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="form-actions">
                <button className="btn btn-primary" type="submit" disabled={busy}>{busy ? 'Estimating…' : 'Estimate price'}</button>
                <button className="btn btn-ghost" type="button" onClick={() => { setForm(applyModel({ ...DEFAULTS, brand: form.brand }, opts, form.brand, null)); setRes(null); setErrors({}) }}>Reset</button>
              </div>
              {apiErr && <div className="notice error"><IconAlert /><span>{apiErr}</span></div>}
            </>
          )}
        </form>

        {res ? <Result res={res} form={form} /> : (
          <div className="card result result-empty">
            <div>
              <IconCar />
              <h3 style={{ fontSize: 17, color: 'var(--text)' }}>Your estimate will appear here</h3>
              <p style={{ marginTop: 8, maxWidth: 340 }}>You'll get a point estimate, a validated price range and the factors behind it.</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
