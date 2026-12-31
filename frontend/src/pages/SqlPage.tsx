import { useEffect, useState } from 'react'
import { AlertCircle, Download, Play, ShieldCheck } from 'lucide-react'
import { api } from '../api'
import type { SqlPreset, SqlRunResponse } from '../types'

export function SqlPage() {
  const [presets, setPresets] = useState<SqlPreset[]>([])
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

  const run = async (sqlOverride?: string) => {
    const q = sqlOverride ?? query
    setRunning(true)
    setError(null)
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

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Read-Only DuckDB SQL Explorer</h1>
          <p className="page-subtitle">
            Query live HI-Medium catalog views (<span className="mono">transactions</span>, <span className="mono">accounts</span>,{' '}
            <span className="mono">features</span>, <span className="mono">test_alerts</span>,{' '}
            <span className="mono">daily_stats</span>, <span className="mono">format_stats</span>,{' '}
            <span className="mono">currency_stats</span>, <span className="mono">top_hubs</span>).
          </p>
        </div>
        <span className="tag tag-positive" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <ShieldCheck size={13} /> Read-only guarded
        </span>
      </div>

      {/* Starter Queries */}
      <section className="grid-3">
        {presets.map((p) => (
          <button
            key={p.id}
            type="button"
            className="surface"
            style={{
              textAlign: 'left',
              padding: '14px 16px',
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
              cursor: 'pointer',
              transition: 'border-color 140ms var(--ease-out)',
            }}
            onClick={() => {
              setQuery(p.sql)
              run(p.sql)
            }}
          >
            <span style={{ fontSize: 13.5, fontWeight: 500, color: 'var(--text-primary)' }}>{p.title}</span>
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{p.description}</span>
          </button>
        ))}
      </section>

      {/* SQL Editor */}
      <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <textarea
          className="sql-editor"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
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
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 12, color: 'var(--text-muted)' }}>
            <span>Row cap:</span>
            <select className="select" style={{ height: 28, fontSize: 12 }} value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
              <option value={100}>100 rows</option>
              <option value={250}>250 rows</option>
              <option value={500}>500 rows</option>
            </select>
            <span>Press Ctrl/Cmd + Enter to execute. DDL, DML, and file readers are blocked.</span>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            {result && result.rows.length > 0 && (
              <button type="button" className="btn" onClick={downloadCsv}>
                <Download size={14} /> Export CSV
              </button>
            )}
            <button type="button" className="btn btn-primary" disabled={running} onClick={() => run()}>
              <Play size={14} /> {running ? 'Running...' : 'Execute Query'}
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className="callout critical">
          <AlertCircle size={16} />
          <div className="mono" style={{ fontSize: 12.5 }}>{error}</div>
        </div>
      )}

      {result && (
        <section className="surface-flush">
          <div className="surface-header">
            <div className="section-title">Results</div>
            <div style={{ display: 'flex', gap: 8 }}>
              <span className="tag tag-neutral mono">{result.row_count} rows{result.truncated ? ' (capped)' : ''}</span>
              <span className="tag tag-accent mono">{result.elapsed_ms} ms</span>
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
                          {val === null ? <span style={{ color: 'var(--text-muted)' }}>NULL</span> : typeof val === 'number' ? Number(val).toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(val)}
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
