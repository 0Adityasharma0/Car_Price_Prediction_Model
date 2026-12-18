const inr = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 0 })

/** 498000 -> "₹4.98 Lakh"; 12500000 -> "₹1.25 Crore" */
export function formatINR(v, { compact = true } = {}) {
  if (v == null || Number.isNaN(v)) return '—'
  if (!compact) return `₹${inr.format(Math.round(v))}`
  if (v >= 1e7) return `₹${(v / 1e7).toFixed(2)} Crore`
  if (v >= 1e5) return `₹${(v / 1e5).toFixed(2)} Lakh`
  return `₹${inr.format(Math.round(v))}`
}

/** short axis label: 450000 -> "4.5L" */
export function shortINR(v) {
  if (v >= 1e7) return `${+(v / 1e7).toFixed(1)}Cr`
  if (v >= 1e5) return `${+(v / 1e5).toFixed(1)}L`
  if (v >= 1e3) return `${+(v / 1e3).toFixed(0)}k`
  return `${v}`
}

export const num = (v, d = 0) => (v == null ? '—' : Number(v).toLocaleString('en-IN', { maximumFractionDigits: d, minimumFractionDigits: d }))
export const pct = (v, d = 1) => (v == null ? '—' : `${Number(v).toFixed(d)}%`)
