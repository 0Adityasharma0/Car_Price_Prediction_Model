const base = { width: 20, height: 20, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round', strokeLinejoin: 'round' }

export const Logo = (p) => (
  <svg viewBox="0 0 32 32" {...p} aria-hidden="true">
    <rect width="32" height="32" rx="9" fill="#141d30" />
    <path d="M7 21a9 9 0 0 1 18 0" fill="none" stroke="#338ced" strokeWidth="2.6" strokeLinecap="round" />
    <path d="M16 21l5-6" stroke="#e76624" strokeWidth="2.6" strokeLinecap="round" />
    <circle cx="16" cy="21" r="2" fill="#efefef" />
  </svg>
)
export const IconGauge = () => <svg {...base}><path d="M12 14l4-4" /><path d="M3.3 18a10 10 0 1 1 17.4 0" /></svg>
export const IconRange = () => <svg {...base}><path d="M3 12h18" /><path d="M7 8v8M17 8v8" /><circle cx="12" cy="12" r="2" /></svg>
export const IconSpark = () => <svg {...base}><path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6" /></svg>
export const IconLayers = () => <svg {...base}><path d="m12 3 9 5-9 5-9-5 9-5z" /><path d="m3 13 9 5 9-5" /></svg>
export const IconAlert = () => <svg {...base} width="16" height="16"><path d="M12 9v4M12 17h.01" /><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z" /></svg>
export const IconInfo = () => <svg {...base} width="16" height="16"><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 8h.01" /></svg>
export const IconArrow = () => <svg {...base} width="16" height="16"><path d="M5 12h14M13 6l6 6-6 6" /></svg>
export const IconCar = (p) => (
  <svg viewBox="0 0 120 64" width="120" height="64" fill="none" {...p} aria-hidden="true">
    <path d="M8 44h104" stroke="#2a3550" strokeWidth="2" strokeLinecap="round" />
    <path d="M14 40c0-6 3-8 10-9l14-3 12-10c3-2 6-3 10-3h18c4 0 7 1 10 4l9 9 9 2c5 1 8 4 8 9v1H14z" stroke="#338ced" strokeWidth="2.2" strokeLinejoin="round" />
    <path d="M52 28l9-8h17l8 8z" stroke="#338ced" strokeOpacity=".5" strokeWidth="1.8" strokeLinejoin="round" />
    <circle cx="36" cy="43" r="7" fill="#0a0e17" stroke="#efefef" strokeWidth="2.2" />
    <circle cx="90" cy="43" r="7" fill="#0a0e17" stroke="#efefef" strokeWidth="2.2" />
  </svg>
)
