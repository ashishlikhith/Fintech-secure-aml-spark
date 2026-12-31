import { useEffect, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { MotionConfig } from 'framer-motion'
import { AppShell } from './components/AppShell'
import { AlertsPage } from './pages/AlertsPage'
import { InvestigatePage } from './pages/InvestigatePage'
import { MethodologyPage } from './pages/MethodologyPage'
import { ModelsPage } from './pages/ModelsPage'
import { OverviewPage } from './pages/OverviewPage'
import { ScorerPage } from './pages/ScorerPage'
import { SqlPage } from './pages/SqlPage'
import type { ThemeMode } from './types'

function getInitialTheme(): ThemeMode {
  if (typeof document !== 'undefined') {
    const attr = document.documentElement.getAttribute('data-theme')
    if (attr === 'dark' || attr === 'light') return attr
  }
  return 'light'
}

export function App() {
  const [theme, setTheme] = useState<ThemeMode>(getInitialTheme)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try {
      localStorage.setItem('meridian-theme', theme)
    } catch {
      // ignore storage failure
    }
  }, [theme])

  const toggleTheme = () => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'))

  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <AppShell theme={theme} onToggleTheme={toggleTheme}>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/alerts" element={<AlertsPage />} />
            <Route path="/investigate" element={<InvestigatePage />} />
            <Route path="/investigate/:txId" element={<InvestigatePage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/scorer" element={<ScorerPage />} />
            <Route path="/sql" element={<SqlPage />} />
            <Route path="/methodology" element={<MethodologyPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </AppShell>
      </BrowserRouter>
    </MotionConfig>
  )
}

export default App
