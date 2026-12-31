import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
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
  group: 'Discover' | 'Workbench'
}

const NAV_ITEMS: NavEntry[] = [
  { to: '/', label: 'Home & Proof', icon: Activity, group: 'Discover' },
  { to: '/models', label: 'Models & Benchmarks', icon: TrendingUp, badge: '6 ds', group: 'Discover' },
  { to: '/scorer', label: 'Live CSV Scorer', icon: FileSpreadsheet, badge: '3 GB', group: 'Workbench' },
  { to: '/alerts', label: 'Alert Triage', icon: AlertTriangle, badge: '30k', group: 'Workbench' },
  { to: '/investigate', label: 'Case Investigation', icon: GitBranch, group: 'Workbench' },
  { to: '/sql', label: 'SQL Explorer', icon: Database, group: 'Workbench' },
  { to: '/methodology', label: 'Methodology', icon: BookOpen, group: 'Workbench' },
]

const PAGE_LABELS: Record<string, string> = {
  '/': 'Meridian AML · Home & Proof',
  '/alerts': 'Alert Triage Queue',
  '/investigate': 'Case Investigation',
  '/models': 'Model Lab & 6-Dataset Benchmark',
  '/scorer': 'Live CSV Scorer & Mapper',
  '/sql': 'Read-Only DuckDB SQL Explorer',
  '/methodology': 'Transparency & Plain-English Guide',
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
  const crumbTitle = PAGE_LABELS[activeBase] ?? 'Workspace'
  const groups: Array<NavEntry['group']> = ['Discover', 'Workbench']

  return (
    <div className="app-shell">
      <ScrollProgressBar />
      <div
        className={`mobile-backdrop ${drawerOpen ? 'open' : ''}`}
        onClick={() => setDrawerOpen(false)}
        aria-hidden="true"
      />

      <aside className={`sidebar ${drawerOpen ? 'open' : ''}`} aria-label="Primary navigation">
        <div className="brand-mark">
          <div className="brand-emblem" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
              <path d="M2 12L5.8 4L8.6 9.6L11.2 5.4L14 12" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div style={{ minWidth: 0 }}>
            <div className="brand-title">Meridian AML</div>
            <div className="brand-sub">Full-data ledger workbench</div>
          </div>
          <button
            type="button"
            className="mobile-menu-btn"
            style={{ marginLeft: 'auto', width: 28, height: 28 }}
            onClick={() => setDrawerOpen(false)}
            aria-label="Close navigation menu"
          >
            <X size={15} strokeWidth={1.6} />
          </button>
        </div>

        <nav className="nav-list">
          {groups.map((grp) => (
            <div key={grp} style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
              <div className="nav-group-label">{grp}</div>
              {NAV_ITEMS.filter((item) => item.group === grp).map((item) => {
                const Icon = item.icon
                const isActive = item.to === '/' ? activeBase === '/' : activeBase === item.to
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    className={`nav-item ${isActive ? 'active' : ''}`}
                    end={item.to === '/'}
                  >
                    {isActive && (
                      <motion.div
                        layoutId="nav-active-pill"
                        className="nav-active-bg"
                        transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                      />
                    )}
                    <Icon size={16} strokeWidth={1.55} />
                    <span>{item.label}</span>
                    {item.badge && <span className="nav-badge">{item.badge}</span>}
                  </NavLink>
                )
              })}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-meta-row">
            <span>Rows evaluated</span>
            <span className="mono">55.2M</span>
          </div>
          <div className="sidebar-meta-row">
            <span>Query engine</span>
            <span className="mono">DuckDB</span>
          </div>
          <div className="sidebar-meta-row">
            <span>Palette</span>
            <span className="mono">{theme === 'light' ? 'Cotton' : 'Obsidian'}</span>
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
            >
              <Menu size={17} strokeWidth={1.6} />
            </button>
            <div className="topbar-title-group">
              <span style={{ fontSize: 13.5, fontWeight: 500, color: 'var(--text-primary)' }}>{crumbTitle}</span>
              <span className="topbar-crumb mono">HI-Medium 31.9M + 5 External</span>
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
              />
              Local DuckDB
            </span>
            <button
              type="button"
              className="theme-toggle"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === 'light' ? 'dark' : 'light'} theme`}
              title={theme === 'light' ? 'Switch to Obsidian Ledger (Dark)' : 'Switch to Archival Cotton (Light)'}
            >
              {theme === 'light' ? <Moon size={14} strokeWidth={1.6} /> : <Sun size={14} strokeWidth={1.6} />}
              <span>{theme === 'light' ? 'Obsidian' : 'Cotton'}</span>
            </button>
          </div>
        </header>

        <main className="page-content">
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
