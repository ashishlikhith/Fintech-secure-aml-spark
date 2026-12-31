import { useCallback, useEffect, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, Download, Eye, FileSpreadsheet, Play, UploadCloud } from 'lucide-react'
import { api, fmtFixed, fmtInt, fmtUsd } from '../api'
import { RouteTag } from '../components/Badges'
import type { AlertItem, ScorerJob } from '../types'

const FIELD_DEFS: Array<{ key: string; label: string; required?: boolean; hint: string }> = [
  { key: 'from_acct', label: 'Sender Account', required: true, hint: 'Origin account / customer ID' },
  { key: 'to_acct', label: 'Receiver Account', required: true, hint: 'Destination account / merchant ID' },
  { key: 'amt_paid', label: 'Amount Paid', required: true, hint: 'Numeric transaction amount' },
  { key: 'ts', label: 'Timestamp (combined)', hint: 'ISO / datetime column' },
  { key: 'date', label: 'Date (split)', hint: 'Used if no combined timestamp' },
  { key: 'time', label: 'Time (split)', hint: 'Paired with split Date' },
  { key: 'step_hours', label: 'Step Hours', hint: 'Integer hour index (e.g. PaySim)' },
  { key: 'amt_recv', label: 'Amount Received', hint: 'Optional FX anchor' },
  { key: 'from_bank', label: 'From Bank / Country', hint: 'Optional origin institution' },
  { key: 'to_bank', label: 'To Bank / Country', hint: 'Optional target institution' },
  { key: 'pay_curr', label: 'Payment Currency', hint: 'Optional currency code/name' },
  { key: 'recv_curr', label: 'Received Currency', hint: 'Optional target currency' },
  { key: 'pay_fmt', label: 'Payment Format / Type', hint: 'Optional channel (ACH, Wire, etc.)' },
  { key: 'label', label: 'Target Label (0/1)', hint: 'Leave blank for unlabeled scoring' },
]

function fmtBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`
  return `${bytes} B`
}

export function ScorerPage() {
  const fileRef = useRef<HTMLInputElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [pendingUpload, setPendingUpload] = useState<{
    job_id: string
    filename: string
    file_size_bytes: number
    headers: string[]
    sample_rows: string[][]
  } | null>(null)
  const [colMap, setColMap] = useState<Record<string, string>>({})
  const [topPct, setTopPct] = useState(0.5)

  const [jobs, setJobs] = useState<ScorerJob[]>([])
  const [activeJob, setActiveJob] = useState<ScorerJob | null>(null)
  const [previewLane, setPreviewLane] = useState<'primary' | 'anomaly'>('primary')
  const [laneTable, setLaneTable] = useState<{ columns: string[]; rows: Array<Array<string | number | null>> } | null>(null)
  const [showSample, setShowSample] = useState(false)
  const [sampleAlerts, setSampleAlerts] = useState<AlertItem[]>([])
  const [loadingSample, setLoadingSample] = useState(false)

  const toggleSamplePreview = async () => {
    if (showSample) {
      setShowSample(false)
      return
    }
    setShowSample(true)
    if (sampleAlerts.length > 0) return
    setLoadingSample(true)
    try {
      const res = await api.alerts({ page: 1, page_size: 10, sort: 'raw_score', order: 'desc' })
      setSampleAlerts(res.items.slice(0, 5))
    } catch {
      // ignore preview error
    } finally {
      setLoadingSample(false)
    }
  }

  const refreshJobs = useCallback(async () => {
    try {
      const res = await api.listScorerJobs()
      setJobs(res.jobs)
    } catch {
      // ignore transient error
    }
  }, [])

  useEffect(() => {
    refreshJobs()
  }, [refreshJobs])

  // Poll active running job cleanly.
  useEffect(() => {
    if (!activeJob || (activeJob.status !== 'queued' && activeJob.status !== 'running')) return
    const id = setInterval(async () => {
      try {
        const updated = await api.getScorerJob(activeJob.job_id)
        setActiveJob(updated)
        if (updated.status === 'completed' || updated.status === 'failed') {
          refreshJobs()
        }
      } catch {
        // ignore poll glitch
      }
    }, 1500)
    return () => clearInterval(id)
  }, [activeJob, refreshJobs])

  useEffect(() => {
    if (!activeJob || activeJob.status !== 'completed') {
      setLaneTable(null)
      return
    }
    api
      .getJobAlerts(activeJob.job_id, previewLane, 50)
      .then(setLaneTable)
      .catch(() => setLaneTable(null))
  }, [activeJob, previewLane])

  const handleFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setError('Please select a .csv file.')
      return
    }
    setError(null)
    setUploading(true)
    try {
      const res = await api.uploadCsv(file)
      setPendingUpload(res)
      setColMap(res.suggested_map)
      refreshJobs()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setUploading(false)
    }
  }

  const handleStartJob = async () => {
    if (!pendingUpload) return
    setError(null)
    try {
      const cleanMap: Record<string, string> = {}
      Object.entries(colMap).forEach(([k, v]) => {
        if (v) cleanMap[k] = v
      })
      const job = await api.startScorerJob(pendingUpload.job_id, cleanMap, topPct)
      setActiveJob(job)
      setPendingUpload(null)
      refreshJobs()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Live CSV Scorer &amp; Upload Mapper</h1>
          <p className="page-subtitle">
            Stream any transaction CSV (labeled or unlabeled, up to 3 GB) through DuckDB cleaning, causal feature extraction,
            PSI drift inspection, and automated 4-way model routing.
          </p>
        </div>
        <div className="header-actions">
          <button type="button" className={`btn ${showSample ? 'btn-primary' : ''}`} onClick={toggleSamplePreview}>
            <Eye size={14} />
            {showSample ? 'Hide Sample Output' : 'Preview Sample Output'}
          </button>
        </div>
      </div>

      {/* Guided 3-Step Indicator */}
      {(() => {
        const step = activeJob?.status === 'completed' ? 3 : pendingUpload || activeJob ? 2 : 1
        return (
          <div className="guided-steps" aria-label="CSV scoring workflow steps">
            <div className={`guided-step ${step === 1 ? 'active' : 'done'}`}>
              <span className="guided-step-badge">{step > 1 ? '✓' : '1'}</span>
              <div>
                <div style={{ fontSize: 13 }}>Upload CSV</div>
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>4 MB chunked stream · up to 3 GB</div>
              </div>
            </div>
            <div className={`guided-step ${step === 2 ? 'active' : step > 2 ? 'done' : ''}`}>
              <span className="guided-step-badge">{step > 2 ? '✓' : '2'}</span>
              <div>
                <div style={{ fontSize: 13 }}>Map &amp; Auto-Route</div>
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Auto-detect headers + PSI drift check</div>
              </div>
            </div>
            <div className={`guided-step ${step === 3 ? 'active' : ''}`}>
              <span className="guided-step-badge">3</span>
              <div>
                <div style={{ fontSize: 13 }}>Review &amp; Export</div>
                <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>Primary + anomaly lane CSV downloads</div>
              </div>
            </div>
          </div>
        )
      })()}

      {/* Real Sample Output Preview */}
      {showSample && (
        <section className="surface-flush">
          <div className="surface-header">
            <div>
              <h2 className="section-title">Sample Scored Output (Top 5 Held-Out HI-Medium Alerts)</h2>
              <p className="section-caption">Shows exact output fields, scores, and top TreeSHAP reason before you upload a CSV</p>
            </div>
            <span className="tag tag-accent mono">Real test_alerts.parquet</span>
          </div>
          <div className="table-wrap">
            {loadingSample ? (
              <div style={{ padding: 20 }}><div className="skeleton" style={{ height: 32 }} /></div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="num">tx_id</th>
                    <th>ts</th>
                    <th>sender -&gt; receiver</th>
                    <th>fmt</th>
                    <th className="num">amt_usd</th>
                    <th className="num">risk_score</th>
                    <th>top_reason</th>
                  </tr>
                </thead>
                <tbody>
                  {sampleAlerts.map((a) => (
                    <tr key={a.tx_id}>
                      <td className="num">{a.tx_id}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{a.ts.replace('T', ' ').slice(0, 16)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{a.sender_key} -&gt; {a.receiver_key}</td>
                      <td>{a.pay_fmt}</td>
                      <td className="num">{fmtUsd(a.amt_usd)}</td>
                      <td className="num" style={{ fontWeight: 500, color: 'var(--critical)' }}>{a.raw_score.toFixed(4)}</td>
                      <td style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                        {a.top_reasons[0] ? `${a.top_reasons[0].label} (+${a.top_reasons[0].shap.toFixed(2)})` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </section>
      )}

      {error && (
        <div className="callout critical">
          <AlertCircle size={16} />
          <div>{error}</div>
        </div>
      )}

      {/* Upload Dropzone */}
      {!pendingUpload && (
        <section
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragging(false)
            const file = e.dataTransfer.files?.[0]
            if (file) handleFile(file)
          }}
          onClick={() => fileRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') fileRef.current?.click()
          }}
        >
          <input
            ref={fileRef}
            type="file"
            accept=".csv"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) handleFile(f)
              e.target.value = ''
            }}
          />
          <UploadCloud size={28} strokeWidth={1.5} style={{ color: 'var(--accent)' }} />
          <div style={{ fontSize: 15, fontWeight: 500, color: 'var(--text-primary)' }}>
            {uploading ? 'Streaming CSV to DuckDB staging...' : 'Drop a transaction CSV here, or click to browse'}
          </div>
          <div style={{ fontSize: 12.5, color: 'var(--text-muted)', maxWidth: '58ch' }}>
            Supports up to 3 GB via 4 MB chunked streaming. Auto-detects IBM AMLSim, SAML-D, PaySim, BankSim, Sparkov, or
            custom banking exports. Unlabeled datasets produce rank-budgeted alerts.
          </div>
        </section>
      )}

      {/* Column Mapping Step */}
      {pendingUpload && (
        <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="section-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="section-title">Map Columns · {pendingUpload.filename}</h2>
              <p className="section-caption">
                {fmtBytes(pendingUpload.file_size_bytes)} · {pendingUpload.headers.length} columns detected (auto-mapped below)
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="btn" onClick={() => setPendingUpload(null)}>Cancel</button>
              <button type="button" className="btn btn-primary" onClick={handleStartJob}>
                <Play size={14} /> Run Routed Scoring
              </button>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(230px, 1fr))', gap: 12 }}>
            {FIELD_DEFS.map((f) => (
              <label key={f.key} style={{ display: 'flex', flexDirection: 'column', gap: 4, fontSize: 12.5 }}>
                <span style={{ fontWeight: 500, color: 'var(--text-primary)' }}>
                  {f.label} {f.required && <span style={{ color: 'var(--critical)' }}>*</span>}
                </span>
                <select
                  className="select"
                  value={colMap[f.key] ?? ''}
                  onChange={(e) => setColMap((prev) => ({ ...prev, [f.key]: e.target.value }))}
                >
                  <option value="">— Not mapped —</option>
                  {pendingUpload.headers.map((h) => (
                    <option key={h} value={h}>{h}</option>
                  ))}
                </select>
                <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{f.hint}</span>
              </label>
            ))}
          </div>

          {/* Rank Budget Slider */}
          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14, maxWidth: 480, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
              <span style={{ fontWeight: 500 }}>Analyst Rank Budget (Top % Flagged)</span>
              <span className="mono">{topPct.toFixed(2)}%</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={5.0}
              step={0.05}
              value={topPct}
              onChange={(e) => setTopPct(Number(e.target.value))}
              className="range-slider"
            />
          </div>

          {/* Sample Rows Preview */}
          <div className="surface-flush">
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    {pendingUpload.headers.map((h) => (
                      <th key={h} className="mono">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {pendingUpload.sample_rows.slice(0, 5).map((r, ri) => (
                    <tr key={ri}>
                      {pendingUpload.headers.map((h, ci) => (
                        <td key={h} className="mono" style={{ fontSize: 11.5 }}>{r[ci] ?? ''}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      {/* Active Job Progress & Results */}
      {activeJob && (
        <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="section-header" style={{ marginBottom: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <FileSpreadsheet size={16} style={{ color: 'var(--accent)' }} />
              <div>
                <h2 className="section-title">{activeJob.filename} · Job {activeJob.job_id}</h2>
                <p className="section-caption">
                  Stage: <span className="mono">{activeJob.stage}</span> · {fmtBytes(activeJob.file_size_bytes)}
                  {activeJob.rows ? ` · ${fmtInt(activeJob.rows)} cleaned rows` : ''}
                </p>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
              {activeJob.routing && <RouteTag route={activeJob.routing.route} />}
              {activeJob.status === 'completed' && (
                <>
                  <a className="btn btn-sm btn-primary" href={`/api/scorer/jobs/${activeJob.job_id}/download?lane=primary`}>
                    <Download size={13} /> Primary CSV
                  </a>
                  <a className="btn btn-sm" href={`/api/scorer/jobs/${activeJob.job_id}/download?lane=anomaly`}>
                    <Download size={13} /> Anomaly CSV
                  </a>
                </>
              )}
            </div>
          </div>

          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${activeJob.progress_pct}%` }} />
          </div>

          {activeJob.status === 'failed' && activeJob.error && (
            <div className="callout critical">
              <AlertCircle size={16} />
              <div>{activeJob.error}</div>
            </div>
          )}

          {activeJob.status === 'completed' && activeJob.profile && activeJob.routing && (
            <>
              <div className="kpi-strip cols-4">
                <div className="kpi-cell">
                  <span className="kpi-label">Primary model</span>
                  <span className="kpi-value" style={{ fontSize: 16 }}>{activeJob.routing.primary_model}</span>
                  <span className="kpi-note">{activeJob.profile.has_labels ? 'Labeled eval mode' : 'Unlabeled scoring mode'}</span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Mean PSI drift</span>
                  <span className="kpi-value">{Number(activeJob.profile.mean_feature_psi ?? 0).toFixed(2)}</span>
                  <span className="kpi-note">Overlap {Number(activeJob.profile.sender_recv_overlap_pct ?? 0).toFixed(1)}%</span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Single-tx senders</span>
                  <span className="kpi-value">{Number(activeJob.profile.single_tx_sender_pct ?? 0).toFixed(1)}%</span>
                  <span className="kpi-note">Unseen fmt {Number(activeJob.profile.unseen_pay_fmt_pct ?? 0).toFixed(1)}%</span>
                </div>
                <div className="kpi-cell">
                  <span className="kpi-label">Budgeted alerts</span>
                  <span className="kpi-value accent">{fmtInt(activeJob.alert_count)}</span>
                  <span className="kpi-note">Top {activeJob.top_pct.toFixed(2)}% rank budget</span>
                </div>
              </div>

              {(activeJob.routing.warnings?.length ?? 0) > 0 && (
                <div className="callout warning">
                  <AlertCircle size={16} />
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                    {activeJob.routing.warnings?.map((w, i) => (
                      <div key={i}>{w}</div>
                    ))}
                  </div>
                </div>
              )}

              {activeJob.metrics && (
                <div className="surface-flush">
                  <div className="surface-header">
                    <h3 className="section-title">Chronological Holdout Metrics (Detected Labels)</h3>
                  </div>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th className="num">PR-AUC</th>
                          <th className="num">Lift</th>
                          <th className="num">ROC-AUC</th>
                          <th className="num">P@1000</th>
                          <th className="num">F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(activeJob.metrics).map(([k, v]: [string, any]) => (
                          <tr key={k}>
                            <td className="mono">{k}</td>
                            <td className="num">{fmtFixed(v.pr_auc, 4)}</td>
                            <td className="num">{v.pr_auc_lift ? `${v.pr_auc_lift}×` : '—'}</td>
                            <td className="num">{fmtFixed(v.roc_auc, 4)}</td>
                            <td className="num">{v.p_at_1000 !== undefined ? `${(v.p_at_1000 * 100).toFixed(1)}%` : '—'}</td>
                            <td className="num">{fmtFixed(v.f1, 4)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Lane Alert Preview */}
              <div className="surface-flush">
                <div className="surface-header">
                  <h3 className="section-title">Top 50 Flagged Alerts Preview</h3>
                  <div className="tab-bar">
                    <button type="button" className={`tab-btn ${previewLane === 'primary' ? 'active' : ''}`} onClick={() => setPreviewLane('primary')}>
                      {previewLane === 'primary' && <span className="tab-active-pill" />}
                      <span>Primary Route</span>
                    </button>
                    <button type="button" className={`tab-btn ${previewLane === 'anomaly' ? 'active' : ''}`} onClick={() => setPreviewLane('anomaly')}>
                      {previewLane === 'anomaly' && <span className="tab-active-pill" />}
                      <span>Separate Anomaly Lane</span>
                    </button>
                  </div>
                </div>
                <div className="table-wrap">
                  {laneTable && laneTable.columns.length > 0 ? (
                    <table className="data-table">
                      <thead>
                        <tr>
                          {laneTable.columns.map((c) => (
                            <th key={c} className="mono">{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {laneTable.rows.map((r, ri) => (
                          <tr key={ri}>
                            {r.map((val, ci) => (
                              <td key={ci} className="mono" style={{ fontSize: 12 }}>
                                {typeof val === 'number' ? Number(val).toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(val ?? '')}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <div className="empty-state">No alert rows available.</div>
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      )}

      {/* Job History */}
      <section className="surface-flush">
        <div className="surface-header">
          <div>
            <h2 className="section-title">Recent Scoring Jobs (SQLite Persisted)</h2>
            <p className="section-caption">Click any job to inspect its router verdict or download alerts</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Job ID</th>
                <th>Filename</th>
                <th className="num">Size</th>
                <th className="num">Rows</th>
                <th>Route</th>
                <th>Status</th>
                <th>Updated</th>
              </tr>
            </thead>
            <tbody>
              {jobs.length === 0 ? (
                <tr>
                  <td colSpan={7}>
                    <div className="empty-state">No uploaded CSV jobs yet. Drop a file above to run the full 4-way router.</div>
                  </td>
                </tr>
              ) : (
                jobs.map((j) => (
                  <tr key={j.job_id} className="clickable" onClick={() => setActiveJob(j)}>
                    <td className="mono">{j.job_id}</td>
                    <td style={{ fontWeight: 500 }}>{j.filename}</td>
                    <td className="num">{fmtBytes(j.file_size_bytes)}</td>
                    <td className="num">{j.rows ? fmtInt(j.rows) : '—'}</td>
                    <td>{j.routing ? <RouteTag route={j.routing.route} /> : '—'}</td>
                    <td>
                      <span
                        className={`tag ${
                          j.status === 'completed'
                            ? 'tag-positive'
                            : j.status === 'failed'
                              ? 'tag-critical'
                              : 'tag-accent'
                        }`}
                      >
                        {j.status === 'completed' && <CheckCircle2 size={12} style={{ marginRight: 4 }} />}
                        {j.status}
                      </span>
                    </td>
                    <td className="mono" style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                      {j.updated_at.replace('T', ' ').slice(0, 16)}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </>
  )
}
