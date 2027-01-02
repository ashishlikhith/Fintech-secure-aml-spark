import { useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  Database,
  FileSpreadsheet,
  GitBranch,
  Menu,
  Moon,
  Sun,
  TrendingUp,
  X,
} from 'lucide-react'
import { ErrorBoundary } from './ErrorBoundary'
import { ScrollProgressBar } from './ShowcaseSections'
import type { ThemeMode } from '../types'

interface NavEntry {
  to: string
  label: string
  icon: typeof Activity
  badge?: string
  group: 'Overview & Data' | 'Investigation' | 'Transparency'
}

const NAV_ITEMS: NavEntry[] = [
  { to: '/overview', label: 'Home & Proof', icon: Activity, group: 'Overview & Data' },
  { to: '/models', label: 'Models & Benchmarks', icon: TrendingUp, badge: '6 ds', group: 'Overview & Data' },
  { to: '/scorer', label: 'Live CSV Scorer', icon: FileSpreadsheet, badge: '3 GB', group: 'Overview & Data' },
  { to: '/alerts', label: 'Alert Triage', icon: AlertTriangle, badge: '30k', group: 'Investigation' },
  { to: '/investigate', label: 'Case Investigation', icon: GitBranch, group: 'Investigation' },
  { to: '/sql', label: 'SQL Explorer', icon: Database, group: 'Transparency' },
  { to: '/methodology', label: 'Methodology', icon: BookOpen, group: 'Transparency' },
]

const PAGE_LABELS: Record<string, string> = {
  '/overview': 'Home & Proof',
  '/alerts': 'Alert Triage',
  '/investigate': 'Case Investigation',
  '/models': 'Models & Benchmarks',
  '/scorer': 'Live CSV Scorer',
  '/sql': 'SQL Explorer',
  '/methodology': 'Methodology',
}

interface AppShellProps {
  theme: ThemeMode
  onToggleTheme: () => void
  children: ReactNode
}

export function AppShell({ theme, onToggleTheme, children }: AppShellProps) {
  const location = useLocation()
  const [drawerOpen, setDrawerOpen] = useState(false)

  useEffect(() => {
    setDrawerOpen(false)
  }, [location.pathname])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDrawerOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const activeBase = location.pathname.startsWith('/investigate') ? '/investigate' : location.pathname
  const crumbTitle = PAGE_LABELS[activeBase] ?? 'Platform'
  const groups: Array<NavEntry['group']> = ['Overview & Data', 'Investigation', 'Transparency']

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>
      <ScrollProgressBar />

      <div
        className={`mobile-backdrop ${drawerOpen ? 'open' : ''}`}
        onClick={() => setDrawerOpen(false)}
        aria-hidden="true"
      />

      <aside className={`sidebar ${drawerOpen ? 'open' : ''}`} aria-label="Platform navigation">
        <div className="brand-mark">
          <Link to="/" className="mkt-brand" aria-label="Meridian AML home">
            <div className="brand-emblem" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                <path
                  d="M2 12L5.8 4L8.6 9.6L11.2 5.4L14 12"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <div style={{ minWidth: 0 }}>
              <div className="brand-title">Meridian AML</div>
              <div className="brand-sub">The Mineral Ledger</div>
            </div>
          </Link>
          <button
            type="button"
            className="mobile-menu-btn"
            style={{ marginLeft: 'auto', width: 28, height: 28 }}
            onClick={() => setDrawerOpen(false)}
            aria-label="Close navigation menu"
          >
            <X size={15} strokeWidth={1.5} />
          </button>
        </div>

        <nav className="nav-list">
          {groups.map((grp) => (
            <div key={grp} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <div className="nav-group-label">{grp}</div>
              {NAV_ITEMS.filter((item) => item.group === grp).map((item) => {
                const Icon = item.icon
                const isActive = activeBase === item.to
                return (
                  <NavLink key={item.to} to={item.to} className={`nav-item ${isActive ? 'active' : ''}`}>
                    {isActive && (
                      <motion.div
                        layoutId="nav-active-pill"
                        className="nav-active-bg"
                        transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                      />
                    )}
                    <Icon size={16} strokeWidth={1.5} aria-hidden="true" />
                    <span>{item.label}</span>
                    {item.badge && <span className="nav-badge">{item.badge}</span>}
                  </NavLink>
                )
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <Link to="/" className="nav-item" style={{ height: 32, padding: '0 8px', fontSize: 12.5 }}>
            <ArrowLeft size={14} strokeWidth={1.5} aria-hidden="true" />
            <span>Back to overview site</span>
          </Link>
          <div className="sidebar-meta-row" style={{ padding: '4px 8px 0' }}>
            <span>Datasets</span>
            <span className="mono">6 (55.2M)</span>
          </div>
          <div className="sidebar-meta-row" style={{ padding: '0 8px' }}>
            <span>Theme</span>
            <span className="mono">{theme === 'light' ? 'Limestone' : 'Obsidian'}</span>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setDrawerOpen((v) => !v)}
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
            >
              <Menu size={17} strokeWidth={1.5} />
            </button>
            <div className="topbar-title-group">
              <span style={{ fontSize: 14, fontWeight: 500, color: 'var(--text-primary)' }}>{crumbTitle}</span>
              <span className="topbar-crumb mono">HI-Medium 31.9M + 5 external</span>
            </div>
          </div>

          <div className="topbar-right">
            <span className="tag tag-neutral mono" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <span
                style={{
                  width: 6,
                  height: 6,
                  borderRadius: '50%',
                  background: 'var(--positive)',
                  display: 'inline-block',
                }}
                aria-hidden="true"
              />
              DuckDB local
            </span>
            <button
              type="button"
              className="theme-toggle"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === 'light' ? 'Obsidian dark' : 'Limestone light'} theme`}
            >
              {theme === 'light' ? <Moon size={14} strokeWidth={1.5} aria-hidden="true" /> : <Sun size={14} strokeWidth={1.5} aria-hidden="true" />}
              <span>{theme === 'light' ? 'Obsidian' : 'Limestone'}</span>
            </button>
          </div>
        </header>

        <main id="main-content" className="page-content">
          <ErrorBoundary resetKey={location.pathname}>
            <AnimatePresence mode="wait">
              <motion.div
                key={location.pathname}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                style={{ display: 'flex', flexDirection: 'column', gap: 'var(--s-6)', minWidth: 0 }}
              >
                {children}
              </motion.div>
            </AnimatePresence>
          </ErrorBoundary>
        </main>
      </div>
    </div>
  )
}
