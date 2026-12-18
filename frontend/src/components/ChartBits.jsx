import { shortINR, formatINR } from '../lib/format.js'

export const COLORS = { s1: '#338ced', s2: '#e76624', s3: '#00a888', grid: 'rgba(255,255,255,0.06)', axis: '#6f7889', text: '#a3abba' }

export const axisProps = {
  stroke: COLORS.axis,
  tick: { fill: COLORS.text, fontSize: 12 },
  tickLine: false,
  axisLine: { stroke: 'rgba(255,255,255,0.12)' },
}

export const priceTick = (v) => shortINR(v)

export function Tip({ active, payload, label, rows, title }) {
  if (!active || !payload || !payload.length) return null
  const d = payload[0].payload
  return (
    <div className="tooltip">
      <div className="t-title">{title ? title(d, label) : label}</div>
      {rows(d).map(([k, v]) => (
        <div className="t-row" key={k}><span>{k}</span><b>{v}</b></div>
      ))}
    </div>
  )
}

export const priceRows = (d) => [
  ['Median price', formatINR(d.median)],
  ['Listings', Number(d.count).toLocaleString('en-IN')],
]

export function ChartCard({ title, sub, children, className = '' }) {
  return (
    <section className={`card chart-card ${className}`}>
      <h3>{title}</h3>
      {sub && <p className="card-sub">{sub}</p>}
      {children}
    </section>
  )
}
