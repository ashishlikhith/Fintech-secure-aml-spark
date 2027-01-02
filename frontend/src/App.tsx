import { useEffect, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { MotionConfig } from 'framer-motion'
import { AppShell } from './components/AppShell'
import { AlertsPage } from './pages/AlertsPage'
import { InvestigatePage } from './pages/InvestigatePage'
import { LandingPage } from './pages/LandingPage'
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
        <Routes>
          <Route path="/" element={<LandingPage theme={theme} onToggleTheme={toggleTheme} />} />
          <Route
            path="/overview"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <OverviewPage />
              </AppShell>
            }
          />
          <Route
            path="/alerts"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <AlertsPage />
              </AppShell>
            }
          />
          <Route
            path="/investigate"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <InvestigatePage />
              </AppShell>
            }
          />
          <Route
            path="/investigate/:txId"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <InvestigatePage />
              </AppShell>
            }
          />
          <Route
            path="/models"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <ModelsPage />
              </AppShell>
            }
          />
          <Route
            path="/scorer"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <ScorerPage />
              </AppShell>
            }
          />
          <Route
            path="/sql"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <SqlPage />
              </AppShell>
            }
          />
          <Route
            path="/methodology"
            element={
              <AppShell theme={theme} onToggleTheme={toggleTheme}>
                <MethodologyPage />
              </AppShell>
            }
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </MotionConfig>
  )
}

export default App
