import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import { AlertCircle, ArrowUpRight, ChevronLeft, ChevronRight, Search, SlidersHorizontal, X } from 'lucide-react'
import { api, fmtFixed, fmtInt, fmtUsd } from '../api'
import { DispositionTag, RiskTag } from '../components/Badges'
import { MetricHint } from '../components/MetricHint'
import { ShapWaterfall } from '../components/ShapWaterfall'
import type { AlertItem, DispositionStatus, ThresholdPreviewResponse } from '../types'

function buildPlainAlertSummary(item: AlertItem): string {
  const drivers = item.top_reasons.filter((r) => r.shap > 0).slice(0, 2)
  const driverText =
    drivers.length === 2
      ? `${drivers[0].label.toLowerCase()} and ${drivers[1].label.toLowerCase()}`
      : drivers.length === 1
        ? drivers[0].label.toLowerCase()
        : 'unusual prior transfer patterns'
  const splitNote =
    item.split === 'test_tail'
      ? ' This record occurred inside the collapsed Sep 17–28 tail period, where base risk was sharply higher.'
      : ''
  return `This ${item.pay_fmt} transfer of ${fmtUsd(item.amt_usd)} (${item.pay_curr}) from ${item.sender_key} to ${item.receiver_key} received a risk score of ${item.raw_score.toFixed(4)} (${item.risk_band} band), driven primarily by ${driverText}.${splitNote}`
}

export function AlertsPage() {
  const [items, setItems] = useState<AlertItem[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const pageSize = 25
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [facets, setFacets] = useState<{
    splits: string[]
    formats: string[]
    currencies: string[]
    risk_bands: string[]
    dispositions: DispositionStatus[]
  }>({ splits: [], formats: [], currencies: [], risk_bands: [], dispositions: ['new', 'reviewing', 'escalated', 'sar_filed', 'cleared'] })

  const [split, setSplit] = useState('')
  const [payFmt, setPayFmt] = useState('')
  const [payCurr, setPayCurr] = useState('')
  const [riskBand, setRiskBand] = useState('')
  const [statusFilter, setStatusFilter] = useState('')
  const [search, setSearch] = useState('')
  const [searchDraft, setSearchDraft] = useState('')
  const [sort, setSort] = useState('raw_score')
  const [order, setOrder] = useState<'asc' | 'desc'>('desc')

  const [threshold, setThreshold] = useState(0.30735)
  const [applyThreshold, setApplyThreshold] = useState(false)
  const [preview, setPreview] = useState<ThresholdPreviewResponse | null>(null)

  const [selected, setSelected] = useState<AlertItem | null>(null)
  const [savingDisp, setSavingDisp] = useState(false)

  useEffect(() => {
    api.alertFacets().then(setFacets).catch(() => {})
  }, [])

  useEffect(() => {
    const t = setTimeout(() => {
      api.thresholdPreview(threshold).then(setPreview).catch(() => {})
    }, 100)
    return () => clearTimeout(t)
  }, [threshold])

  const loadAlerts = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await api.alerts({
        split: split || undefined,
        pay_fmt: payFmt || undefined,
        pay_curr: payCurr || undefined,
        risk_band: riskBand || undefined,
        status: statusFilter || undefined,
        search: search || undefined,
        min_score: applyThreshold ? threshold : 0,
        sort,
        order,
        page,
        page_size: pageSize,
      })
      setItems(res.items)
      setTotal(res.total)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }, [split, payFmt, payCurr, riskBand, statusFilter, search, applyThreshold, threshold, sort, order, page])

  useEffect(() => {
    loadAlerts()
  }, [loadAlerts])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSelected(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const handleDisposition = async (txId: number, nextStatus: DispositionStatus) => {
    setSavingDisp(true)
    try {
      const res = await api.setDisposition(txId, nextStatus)
      setItems((prev) => prev.map((it) => (it.tx_id === txId ? { ...it, status: res.status, status_updated_at: res.updated_at } : it)))
      setSelected((prev) => (prev && prev.tx_id === txId ? { ...prev, status: res.status, status_updated_at: res.updated_at } : prev))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setSavingDisp(false)
    }
  }

  const toggleSort = (col: string) => {
    if (sort === col) setOrder((o) => (o === 'desc' ? 'asc' : 'desc'))
    else {
      setSort(col)
      setOrder('desc')
    }
    setPage(1)
  }

  const totalPages = Math.max(1, Math.ceil(total / pageSize))
  const selMetric = preview?.selected
  const ruleBase = preview?.baseline_rule

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Alert Triage</h1>
          <p className="page-subtitle">
            30,000 highest-risk held-out evaluation transfers prioritized by risk score, with plain-English explanations
            and local SQLite review statuses.
          </p>
        </div>
        <div className="header-actions">
          <span className="tag tag-neutral mono">{fmtInt(total)} matching alerts</span>
        </div>
      </div>

      {/* Live Threshold / Budget Simulator */}
      <section className="surface" aria-label="Operating threshold simulator">
        <div className="section-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <SlidersHorizontal size={15} strokeWidth={1.6} style={{ color: 'var(--accent)' }} aria-hidden="true" />
            <h2 className="section-title">Operating Threshold &amp; Workload Simulator</h2>
          </div>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 12.5, color: 'var(--text-secondary)', cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={applyThreshold}
              onChange={(e) => {
                setApplyThreshold(e.target.checked)
                setPage(1)
              }}
            />
            Filter queue to score ≥ {threshold.toFixed(3)}
          </label>
        </div>

        <div className="grid-asymmetric" style={{ alignItems: 'center', gap: 24 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Model score cutoff</span>
              <span className="mono" style={{ fontWeight: 500, color: 'var(--text-primary)' }}>
                {threshold.toFixed(4)}
                {Math.abs(threshold - 0.30735) < 0.01 ? ' (validation best F1)' : ''}
              </span>
            </div>
            <input
              type="range"
              min={0.01}
              max={0.99}
              step={0.005}
              value={threshold}
              onChange={(e) => {
                setThreshold(Number(e.target.value))
                if (applyThreshold) setPage(1)
              }}
              className="range-slider"
              aria-label="Raw score alert threshold"
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11.5, color: 'var(--text-muted)' }}>
              <span>Catch more (0.01)</span>
              <button
                type="button"
                className="btn btn-sm btn-subtle"
                onClick={() => {
                  setThreshold(0.30735)
                  setPage(1)
                }}
              >
                Reset best F1 (0.307)
              </button>
              <span>Fewer false alarms (0.99)</span>
            </div>
          </div>

          <div className="kpi-strip">
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">Alerts / day</span>
              <span className="kpi-value" style={{ fontSize: 18 }}>
                {selMetric ? fmtInt(selMetric.alerts_per_day) : '—'}
              </span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>
                {ruleBase ? `Rule: ${fmtInt(ruleBase.alerts_per_day)}` : ''}
              </span>
            </div>
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">
                Precision
                <MetricHint
                  label="Precision"
                  explanation="Of the alerts flagged at this cutoff, what share matched laundering labels in the evaluation data."
                />
              </span>
              <span className="kpi-value positive" style={{ fontSize: 18 }}>
                {selMetric ? `${(selMetric.precision * 100).toFixed(1)}%` : '—'}
              </span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>
                {selMetric ? `TP ${fmtInt(selMetric.tp)} / FP ${fmtInt(selMetric.fp)}` : ''}
              </span>
            </div>
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">
                Recall
                <MetricHint
                  label="Recall"
                  explanation="Of all suspicious transactions in the test period, what share are caught at this cutoff."
                />
              </span>
              <span className="kpi-value accent" style={{ fontSize: 18 }}>
                {selMetric ? `${(selMetric.recall * 100).toFixed(1)}%` : '—'}
              </span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>
                {selMetric ? `Missed ${fmtInt(selMetric.fn)}` : ''}
              </span>
            </div>
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">
                F1 Score
                <MetricHint
                  label="F1 Score"
                  explanation="Single balance metric combining Precision and Recall (1.0 is perfect)."
                />
              </span>
              <span className="kpi-value" style={{ fontSize: 18 }}>
                {selMetric ? fmtFixed(selMetric.f1, 4) : '—'}
              </span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>
                {ruleBase ? `Rule F1: ${fmtFixed(ruleBase.f1, 3)}` : ''}
              </span>
            </div>
          </div>
        </div>
      </section>

      {error && (
        <div className="callout critical" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <div>{error}</div>
        </div>
      )}

      {/* Filter Bar + Table */}
      <section className="surface-flush">
        <div className="surface-header" style={{ gap: 10 }}>
          <form
            className="filter-bar"
            onSubmit={(e) => {
              e.preventDefault()
              setSearch(searchDraft)
              setPage(1)
            }}
          >
            <div style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
              <Search size={14} style={{ position: 'absolute', left: 10, color: 'var(--text-muted)', pointerEvents: 'none' }} aria-hidden="true" />
              <input
                type="text"
                className="input"
                style={{ paddingLeft: 30, width: 220 }}
                placeholder="Search tx_id, account, bank..."
                value={searchDraft}
                onChange={(e) => setSearchDraft(e.target.value)}
                aria-label="Search transactions"
              />
            </div>

            <select className="select" value={split} onChange={(e) => { setSplit(e.target.value); setPage(1) }} aria-label="Filter by split">
              <option value="">All splits</option>
              {facets.splits.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>

            <select className="select" value={payFmt} onChange={(e) => { setPayFmt(e.target.value); setPage(1) }} aria-label="Filter by payment format">
              <option value="">All formats</option>
              {facets.formats.map((f) => (
                <option key={f} value={f}>{f}</option>
              ))}
            </select>

            <select className="select" value={payCurr} onChange={(e) => { setPayCurr(e.target.value); setPage(1) }} aria-label="Filter by currency">
              <option value="">All currencies</option>
              {facets.currencies.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>

            <select className="select" value={riskBand} onChange={(e) => { setRiskBand(e.target.value); setPage(1) }} aria-label="Filter by risk band">
              <option value="">All bands</option>
              {facets.risk_bands.map((b) => (
                <option key={b} value={b}>{b}</option>
              ))}
            </select>

            <select className="select" value={statusFilter} onChange={(e) => { setStatusFilter(e.target.value); setPage(1) }} aria-label="Filter by disposition status">
              <option value="">All statuses</option>
              {facets.dispositions.map((st) => (
                <option key={st} value={st}>{st.replace('_', ' ')}</option>
              ))}
            </select>

            <button type="submit" className="btn btn-sm">Apply</button>
          </form>
        </div>

        <div className="table-wrap">
          <table className="data-table alerts-compact">
            <thead>
              <tr>
                <th className="num" onClick={() => toggleSort('tx_id')} style={{ cursor: 'pointer' }}>TX ID</th>
                <th onClick={() => toggleSort('ts')} style={{ cursor: 'pointer' }}>Time / Split</th>
                <th>Sender → Receiver</th>
                <th>Fmt</th>
                <th className="num" onClick={() => toggleSort('amt_usd')} style={{ cursor: 'pointer' }}>USD</th>
                <th className="num" onClick={() => toggleSort('raw_score')} style={{ cursor: 'pointer' }}>Score</th>
                <th>Band</th>
                <th>Top Driver</th>
                <th>Label</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {loading ? (
                Array.from({ length: 8 }).map((_, idx) => (
                  <tr key={idx}>
                    <td colSpan={10}><div className="skeleton" style={{ height: 22 }} /></td>
                  </tr>
                ))
              ) : items.length === 0 ? (
                <tr>
                  <td colSpan={10}>
                    <div className="empty-state">No alerts match these filters. Try widening the cutoff or clearing a filter.</div>
                  </td>
                </tr>
              ) : (
                items.map((it) => {
                  const topDrv = it.top_reasons[0]
                  return (
                    <tr
                      key={it.tx_id}
                      className={`clickable ${selected?.tx_id === it.tx_id ? 'selected' : ''}`}
                      onClick={() => setSelected(it)}
                    >
                      <td className="num">{it.tx_id}</td>
                      <td>
                        <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)', lineHeight: 1.3 }}>
                          {it.ts.replace('T', ' ').slice(5, 16)}
                        </div>
                        <div style={{ fontSize: 10.5, color: it.split === 'test_tail' ? 'var(--warning)' : 'var(--text-muted)' }}>
                          {it.split === 'test_tail' ? 'tail' : 'normal'}
                        </div>
                      </td>
                      <td>
                        <div className="mono" style={{ fontSize: 11, lineHeight: 1.35 }}>
                          <div>{it.sender_key}</div>
                          <div style={{ color: 'var(--text-muted)' }}>→ {it.receiver_key}</div>
                        </div>
                      </td>
                      <td style={{ fontSize: 12 }}>{it.pay_fmt}</td>
                      <td className="num">{fmtUsd(it.amt_usd)}</td>
                      <td className="num" style={{ fontWeight: 500 }}>{it.raw_score.toFixed(4)}</td>
                      <td><RiskTag band={it.risk_band} /></td>
                      <td style={{ fontSize: 11.5, color: 'var(--text-secondary)', maxWidth: 148, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {topDrv ? `${topDrv.label} (+${topDrv.shap.toFixed(2)})` : '—'}
                      </td>
                      <td>
                        <span className={`tag ${it.label === 1 ? 'tag-critical' : 'tag-neutral'}`}>
                          {it.label === 1 ? 'Pos' : 'Norm'}
                        </span>
                      </td>
                      <td onClick={(e) => e.stopPropagation()}>
                        <select
                          className="select"
                          style={{ height: 26, fontSize: 11.5, padding: '0 6px' }}
                          value={it.status}
                          onChange={(e) => handleDisposition(it.tx_id, e.target.value as DispositionStatus)}
                          aria-label={`Set disposition for transaction ${it.tx_id}`}
                        >
                          <option value="new">New</option>
                          <option value="reviewing">Reviewing</option>
                          <option value="escalated">Escalated</option>
                          <option value="sar_filed">SAR Filed</option>
                          <option value="cleared">Cleared</option>
                        </select>
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            padding: '12px 18px',
            borderTop: '1px solid var(--border)',
            fontSize: 12.5,
            color: 'var(--text-secondary)',
          }}
        >
          <span className="mono">
            Page {page} of {totalPages} · {fmtInt(total)} rows
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" className="btn btn-sm" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
              <ChevronLeft size={14} aria-hidden="true" /> Prev
            </button>
            <button type="button" className="btn btn-sm" disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)}>
              Next <ChevronRight size={14} aria-hidden="true" />
            </button>
          </div>
        </div>
      </section>

      {/* Quick Investigation Slide-Over Drawer */}
      <AnimatePresence>
        {selected && (
          <>
            <motion.div
              className="drawer-backdrop"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.18 }}
              onClick={() => setSelected(null)}
            />
            <motion.aside
              className="drawer-panel"
              role="dialog"
              aria-modal="true"
              aria-label={`Quick investigation for transaction ${selected.tx_id}`}
              initial={{ x: '100%' }}
              animate={{ x: 0 }}
              exit={{ x: '100%' }}
              transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
            >
              <div className="drawer-header">
                <div>
                  <div className="mono" style={{ fontSize: 15, fontWeight: 500 }}>
                    Transaction #{selected.tx_id}
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>{selected.ts.replace('T', ' ')}</div>
                </div>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <Link to={`/investigate/${selected.tx_id}`} className="btn btn-sm btn-primary">
                    Full Case View
                    <ArrowUpRight size={13} aria-hidden="true" />
                  </Link>
                  <button type="button" className="btn btn-sm btn-icon" onClick={() => setSelected(null)} aria-label="Close drawer">
                    <X size={15} aria-hidden="true" />
                  </button>
                </div>
              </div>

              <div className="drawer-body">
                {/* Plain-English summary */}
                <div className="callout">
                  <AlertCircle size={15} aria-hidden="true" />
                  <div>
                    <strong style={{ display: 'block', marginBottom: 2, color: 'var(--text-primary)' }}>
                      Why this alert deserves attention
                    </strong>
                    {buildPlainAlertSummary(selected)}
                  </div>
                </div>

                <div className="kpi-strip cols-3">
                  <div className="kpi-cell" style={{ padding: 12 }}>
                    <span className="kpi-label">
                      Raw Score
                      <MetricHint
                        label="Model risk score"
                        explanation="Higher values mean the transaction resembles historical laundering patterns more closely."
                      />
                    </span>
                    <span className="kpi-value critical" style={{ fontSize: 18 }}>{selected.raw_score.toFixed(4)}</span>
                  </div>
                  <div className="kpi-cell" style={{ padding: 12 }}>
                    <span className="kpi-label">Amount (USD)</span>
                    <span className="kpi-value" style={{ fontSize: 18 }}>{fmtUsd(selected.amt_usd)}</span>
                  </div>
                  <div className="kpi-cell" style={{ padding: 12 }}>
                    <span className="kpi-label">
                      Calib. Prob
                      <MetricHint
                        label="Calibrated probability"
                        explanation="Estimated likelihood of a positive label on traffic matching the HI-Medium evaluation window."
                      />
                    </span>
                    <span className="kpi-value" style={{ fontSize: 18 }}>{(selected.calibrated_prob * 100).toFixed(1)}%</span>
                  </div>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, fontSize: 12.5 }}>
                  <div>
                    <div style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>Sender</div>
                    <div className="mono" style={{ fontWeight: 500 }}>{selected.sender_key}</div>
                  </div>
                  <div>
                    <div style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>Receiver</div>
                    <div className="mono" style={{ fontWeight: 500 }}>{selected.receiver_key}</div>
                  </div>
                  <div>
                    <div style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>Channel / Currency</div>
                    <div>{selected.pay_fmt} · {selected.pay_curr}</div>
                  </div>
                  <div>
                    <div style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>Evaluation label</div>
                    <div>{selected.label === 1 ? 'Labeled Laundering' : 'Legitimate / Normal'}</div>
                  </div>
                </div>

                <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14 }}>
                  <div className="section-title" style={{ marginBottom: 10 }}>Exact TreeSHAP Explanation</div>
                  <ShapWaterfall reasons={selected.top_reasons} />
                </div>

                <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                    <span className="section-title">Analyst Disposition (Local SQLite)</span>
                    <DispositionTag status={selected.status} />
                  </div>
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {(['reviewing', 'escalated', 'sar_filed', 'cleared'] as DispositionStatus[]).map((st) => (
                      <button
                        key={st}
                        type="button"
                        disabled={savingDisp}
                        className={`btn btn-sm ${selected.status === st ? 'btn-primary' : ''}`}
                        onClick={() => handleDisposition(selected.tx_id, st)}
                      >
                        {st === 'sar_filed' ? 'File SAR' : st.charAt(0).toUpperCase() + st.slice(1)}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </motion.aside>
          </>
        )}
      </AnimatePresence>
    </>
  )
}
