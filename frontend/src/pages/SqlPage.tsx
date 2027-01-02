import { useEffect, useState } from 'react'
import { AlertCircle, Download, Play, ShieldCheck } from 'lucide-react'
import { api } from '../api'
import type { SqlPreset, SqlRunResponse } from '../types'

type SqlMode = 'guided' | 'advanced'

const PRESET_CATEGORIES: Record<string, { category: string; plainTakeaway: string }> = {
  daily_trend: {
    category: 'Traffic & Risk',
    plainTakeaway: 'Shows transactions and flagged counts per day so you can spot the Sep 17 volume drop.',
  },
  format_lift: {
    category: 'Channels & Hubs',
    plainTakeaway: 'Breaks down volume and laundering positives by payment method (ACH, Cheque, Wire, etc.).',
  },
  cross_currency: {
    category: 'Audit Checks',
    plainTakeaway: 'Verifies whether cross-currency payments contain any labeled laundering records in HI-Medium.',
  },
  top_alerts: {
    category: 'Audit Checks',
    plainTakeaway: 'Lists the highest-scoring legitimate transfers so analysts can study model false alarms.',
  },
  bank_070_hubs: {
    category: 'Channels & Hubs',
    plainTakeaway: 'Inspects the busiest high-volume hub accounts and checks whether they carry any ACH traffic.',
  },
  currency_breakdown: {
    category: 'Traffic & Risk',
    plainTakeaway: 'Summarizes total USD-normalized volume and positive rates across all 15 currencies.',
  },
}

const CATEGORY_ORDER = ['Traffic & Risk', 'Audit Checks', 'Channels & Hubs']

export function SqlPage() {
  const [mode, setMode] = useState<SqlMode>('guided')
  const [presets, setPresets] = useState<SqlPreset[]>([])
  const [activePresetId, setActivePresetId] = useState<string | null>(null)
  const [query, setQuery] = useState(
    'SELECT pay_fmt, tx_count, positives, ROUND(rate * 100, 4) AS rate_pct, self_transfers\nFROM format_stats\nORDER BY positives DESC;',
  )
  const [limit, setLimit] = useState(250)
  const [running, setRunning] = useState(false)
  const [result, setResult] = useState<SqlRunResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.sqlPresets().then((r) => setPresets(r.presets)).catch(() => {})
  }, [])

  const run = async (sqlOverride?: string, presetId?: string) => {
    const q = sqlOverride ?? query
    setRunning(true)
    setError(null)
    if (presetId !== undefined) setActivePresetId(presetId)
    try {
      const res = await api.runSql(q, limit)
      setResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setResult(null)
    } finally {
      setRunning(false)
    }
  }

  const downloadCsv = () => {
    if (!result) return
    const esc = (v: unknown) => {
      const s = v === null || v === undefined ? '' : String(v)
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s
    }
    const csv = [result.columns.map(esc).join(','), ...result.rows.map((r) => r.map(esc).join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'meridian_duckdb_query.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  const activePreset = presets.find((p) => p.id === activePresetId)

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">SQL Explorer</h1>
          <p className="page-subtitle">
            Start in <strong>Guided Mode</strong> to answer common audit questions with one click, or switch to{' '}
            <strong>Advanced Mode</strong> to write custom read-only DuckDB queries.
          </p>
        </div>
        <div className="header-actions">
          <span className="tag tag-positive" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
            <ShieldCheck size={13} aria-hidden="true" /> Read-only guarded
          </span>
          <div className="tab-bar" role="tablist" aria-label="SQL explorer mode">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'guided'}
              className={`tab-btn ${mode === 'guided' ? 'active' : ''}`}
              onClick={() => setMode('guided')}
            >
              {mode === 'guided' && <span className="tab-active-pill" />}
              <span>Guided Mode</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'advanced'}
              className={`tab-btn ${mode === 'advanced' ? 'active' : ''}`}
              onClick={() => setMode('advanced')}
            >
              {mode === 'advanced' && <span className="tab-active-pill" />}
              <span>Advanced Mode</span>
            </button>
          </div>
        </div>
      </div>

      {mode === 'guided' ? (
        <section style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {CATEGORY_ORDER.map((cat) => {
            const catItems = presets.filter((p) => (PRESET_CATEGORIES[p.id]?.category ?? 'Audit Checks') === cat)
            if (catItems.length === 0) return null
            return (
              <div key={cat}>
                <h2 className="sql-cat-title">{cat}</h2>
                <div className="grid-2">
                  {catItems.map((p) => {
                    const meta = PRESET_CATEGORIES[p.id]
                    const isActive = activePresetId === p.id
                    return (
                      <button
                        key={p.id}
                        type="button"
                        className={`sql-preset-card ${isActive ? 'active' : ''}`}
                        disabled={running}
                        onClick={() => {
                          setQuery(p.sql)
                          run(p.sql, p.id)
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                          <span style={{ fontSize: 14.5, fontWeight: 500, color: 'var(--text-primary)' }}>{p.title}</span>
                          <span className="tag tag-neutral mono" style={{ fontSize: 11 }}>Run →</span>
                        </div>
                        <span style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                          {meta?.plainTakeaway ?? p.description}
                        </span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )
          })}
          {presets.length === 0 && (
            <div className="empty-state surface">Loading guided analysis questions...</div>
          )}
        </section>
      ) : (
        <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
            Available views:{' '}
            <span className="mono">
              transactions, accounts, features, test_alerts, daily_stats, format_stats, currency_stats, top_hubs
            </span>
          </div>
          <textarea
            className="sql-editor"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setActivePresetId(null)
            }}
            onKeyDown={(e) => {
              if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
                e.preventDefault()
                run()
              }
            }}
            aria-label="Read-only DuckDB SQL query editor"
            spellCheck={false}
          />
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 12, color: 'var(--text-muted)', flexWrap: 'wrap' }}>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                <span>Row cap:</span>
                <select className="select" style={{ height: 28, fontSize: 12 }} value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
                  <option value={100}>100 rows</option>
                  <option value={250}>250 rows</option>
                  <option value={500}>500 rows</option>
                </select>
              </label>
              <span>Ctrl/Cmd + Enter to run. Write statements, DDL, and arbitrary file readers are blocked.</span>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              {result && result.rows.length > 0 && (
                <button type="button" className="btn" onClick={downloadCsv}>
                  <Download size={14} aria-hidden="true" /> Export CSV
                </button>
              )}
              <button type="button" className="btn btn-primary" disabled={running} onClick={() => run()}>
                <Play size={14} aria-hidden="true" /> {running ? 'Running...' : 'Execute Query'}
              </button>
            </div>
          </div>
        </section>
      )}

      {error && (
        <div className="callout critical" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <div className="mono" style={{ fontSize: 12.5 }}>{error}</div>
        </div>
      )}

      {result && (
        <section className="surface-flush">
          <div className="surface-header">
            <div>
              <div className="section-title">
                {activePreset ? `Results · ${activePreset.title}` : 'Query Results'}
              </div>
              {activePreset && (
                <p className="section-caption">{activePreset.description}</p>
              )}
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              <span className="tag tag-neutral mono">{result.row_count} rows{result.truncated ? ' (capped)' : ''}</span>
              <span className="tag tag-accent mono">{result.elapsed_ms} ms</span>
              {result.rows.length > 0 && (
                <button type="button" className="btn btn-sm" onClick={downloadCsv}>
                  <Download size={13} aria-hidden="true" /> Export CSV
                </button>
              )}
            </div>
          </div>
          <div className="table-wrap">
            {result.columns.length > 0 ? (
              <table className="data-table">
                <thead>
                  <tr>
                    {result.columns.map((c) => (
                      <th key={c} className="mono">{c}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.rows.map((r, ri) => (
                    <tr key={ri}>
                      {r.map((val, ci) => (
                        <td key={ci} className="mono" style={{ fontSize: 12 }}>
                          {val === null ? (
                            <span style={{ color: 'var(--text-muted)' }}>NULL</span>
                          ) : typeof val === 'number' ? (
                            Number(val).toLocaleString(undefined, { maximumFractionDigits: 4 })
                          ) : (
                            String(val)
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="empty-state">Query returned no columns.</div>
            )}
          </div>
        </section>
      )}
    </>
  )
}
