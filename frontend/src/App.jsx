import { Suspense, lazy, useEffect, useState } from 'react'
import { NavLink, Route, Routes, useLocation, Link } from 'react-router-dom'
import Home from './pages/Home.jsx'
import Estimator from './pages/Estimator.jsx'
const Analytics = lazy(() => import('./pages/Analytics.jsx'))
const Methodology = lazy(() => import('./pages/Methodology.jsx'))
import { Logo } from './components/Icons.jsx'

function Nav() {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  useEffect(() => { setOpen(false); window.scrollTo(0, 0) }, [pathname])
  return (
    <header className="nav">
      <div className="container nav-inner">
        <Link to="/" className="brand" aria-label="AutoValuate home">
          <Logo className="brand-mark" />
          <span>Auto<b>Valuate</b></span>
        </Link>
        <button className="menu-btn" aria-label="Toggle menu" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M4 7h16M4 12h16M4 17h16" /></svg>
        </button>
        <nav className={`nav-links ${open ? 'open' : ''}`}>
          <NavLink to="/" end>Overview</NavLink>
          <NavLink to="/analytics">Analytics</NavLink>
          <NavLink to="/methodology">Methodology</NavLink>
          <Link to="/estimate" className="btn btn-primary btn-sm nav-cta">Estimate your car</Link>
        </nav>
      </div>
    </header>
  )
}

function Footer() {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <span>AutoValuate · ML resale-price estimates from {`CarDekho`} listings. Estimates, not offers.</span>
        <span>
          Built by Aditya Sharma ·{' '}
          <a href="https://github.com/0Adityasharma0/Car_Price_Prediction_Model" target="_blank" rel="noreferrer" style={{ color: 'var(--text-2)' }}>Source on GitHub</a>
        </span>
      </div>
    </footer>
  )
}

export default function App() {
  return (
    <>
      <Nav />
      <main>
        <Suspense fallback={<div className="container page-head"><div className="skeleton" style={{ height: 320 }} /></div>}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route path="/estimate" element={<Estimator />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/methodology" element={<Methodology />} />
          <Route path="*" element={<div className="container page-head"><h1>Page not found</h1><p><Link to="/" style={{ color: 'var(--accent)' }}>Back to overview</Link></p></div>} />
        </Routes>
        </Suspense>
      </main>
      <Footer />
    </>
  )
}
