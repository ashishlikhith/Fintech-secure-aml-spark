import { useCallback, useEffect, useRef, useState } from 'react'
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Download,
  Eye,
  FileSpreadsheet,
  Play,
  RotateCcw,
  UploadCloud,
} from 'lucide-react'
import { api, fmtFixed, fmtInt, fmtUsd } from '../api'
import { RouteTag } from '../components/Badges'
import { MetricHint } from '../components/MetricHint'
import type { AlertItem, CsvValidation, ScorerJob } from '../types'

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

const WIZARD_STEPS = [
  { num: 1, title: 'Upload CSV', sub: 'Stream up to 3 GB' },
  { num: 2, title: 'Validate', sub: 'Quality & blanks check' },
  { num: 3, title: 'Map & Configure', sub: 'Columns & review budget' },
  { num: 4, title: 'Run Analysis', sub: 'Features & auto-routing' },
  { num: 5, title: 'Review Results', sub: 'Alerts & CSV export' },
]

const STAGE_LABELS: Record<string, string> = {
  awaiting_mapping: 'Waiting for column confirmation',
  queued: 'Queued for processing',
  ingesting: 'Cleaning CSV & converting currencies with DuckDB',
  extracting_features: 'Computing backward-looking behavioral features',
  profiling_and_routing: 'Measuring drift (PSI) and selecting safest model lane',
  scoring: 'Scoring transactions and ranking alerts',
  done: 'Complete — ready for review and export',
}

interface PendingUpload {
  job_id: string
  filename: string
  file_size_bytes: number
  headers: string[]
  sample_rows: string[][]
  validation: CsvValidation
}

function fmtBytes(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(2)} GB`
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(1)} MB`
  if (bytes >= 1e3) return `${(bytes / 1e3).toFixed(0)} KB`
  return `${bytes} B`
}

export function ScorerPage() {
  const fileRef = useRef<HTMLInputElement | null>(null)
  const alertRef = useRef<HTMLDivElement | null>(null)
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [pendingUpload, setPendingUpload] = useState<PendingUpload | null>(null)
  const [wizardStage, setWizardStage] = useState<'upload' | 'validate' | 'map'>('upload')
  const [colMap, setColMap] = useState<Record<string, string>>({})
  const [topPct, setTopPct] = useState(0.5)

  const [jobs, setJobs] = useState<ScorerJob[]>([])
  const [activeJob, setActiveJob] = useState<ScorerJob | null>(null)
  const [previewLane, setPreviewLane] = useState<'primary' | 'anomaly'>('primary')
  const [laneTable, setLaneTable] = useState<{ columns: string[]; rows: Array<Array<string | number | null>> } | null>(null)
  const [showSample, setShowSample] = useState(false)
  const [sampleAlerts, setSampleAlerts] = useState<AlertItem[]>([])
  const [loadingSample, setLoadingSample] = useState(false)

  const focusError = (msg: string) => {
    setError(msg)
    requestAnimationFrame(() => alertRef.current?.focus())
  }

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

  const resetToUpload = () => {
    setPendingUpload(null)
    setActiveJob(null)
    setWizardStage('upload')
    setError(null)
  }

  const handleFile = async (file: File) => {
    if (!file.name.toLowerCase().endsWith('.csv')) {
      focusError('Please select a .csv file. Excel workbooks should be exported as CSV first.')
      return
    }
    setError(null)
    setActiveJob(null)
    setUploading(true)
    try {
      const res = await api.uploadCsv(file)
      setPendingUpload(res)
      setColMap(res.suggested_map)
      setWizardStage('validate')
      refreshJobs()
    } catch (err) {
      focusError(err instanceof Error ? err.message : String(err))
    } finally {
      setUploading(false)
    }
  }

  const handleStartJob = async () => {
    if (!pendingUpload) return
    const missingReq: string[] = []
    if (!colMap.from_acct) missingReq.push('Sender Account')
    if (!colMap.to_acct) missingReq.push('Receiver Account')
    if (!colMap.amt_paid) missingReq.push('Amount Paid')
    if (!colMap.ts && !colMap.step_hours && !colMap.date) missingReq.push('Timestamp, Date, or Step Hours')
    if (missingReq.length > 0) {
      focusError(`Please map required columns before starting analysis: ${missingReq.join(', ')}.`)
      return
    }
    setError(null)
    try {
      const cleanMap: Record<string, string> = {}
      Object.entries(colMap).forEach(([k, v]) => {
        if (v) cleanMap[k] = v
      })
      const job = await api.startScorerJob(pendingUpload.job_id, cleanMap, topPct)
      setActiveJob(job)
      setPendingUpload(null)
      setWizardStage('upload')
      refreshJobs()
    } catch (err) {
      focusError(err instanceof Error ? err.message : String(err))
    }
  }

  const currentStep = activeJob
    ? activeJob.status === 'completed' || activeJob.status === 'failed'
      ? 5
      : 4
    : pendingUpload
      ? wizardStage === 'validate'
        ? 2
        : 3
      : 1

  const missingEntries = pendingUpload
    ? Object.entries(pendingUpload.validation?.missing_by_col ?? {}).filter(([, count]) => count > 0)
    : []

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Live CSV Scorer</h1>
          <p className="page-subtitle">
            Upload your own transaction CSV (with or without labels, up to 3 GB). Meridian validates data quality, maps
            columns, checks for drift, selects the safest model lane, and outputs downloadable alert files.
          </p>
        </div>
        <div className="header-actions">
          {(pendingUpload || activeJob) && (
            <button type="button" className="btn" onClick={resetToUpload}>
              <RotateCcw size={14} aria-hidden="true" />
              New Upload
            </button>
          )}
          <button type="button" className={`btn ${showSample ? 'btn-primary' : ''}`} onClick={toggleSamplePreview}>
            <Eye size={14} aria-hidden="true" />
            {showSample ? 'Hide Sample Output' : 'Preview Sample Output'}
          </button>
        </div>
      </div>

      {/* 5-Step Guided Workflow Indicator */}
      <ol className="guided-steps" style={{ listStyle: 'none', margin: 0, padding: 0 }} aria-label="CSV scoring workflow steps">
        {WIZARD_STEPS.map((s) => {
          const state = currentStep > s.num ? 'done' : currentStep === s.num ? 'active' : ''
          return (
            <li key={s.num} className={`guided-step ${state}`} aria-current={currentStep === s.num ? 'step' : undefined}>
              <span className="guided-step-badge">{currentStep > s.num ? '✓' : s.num}</span>
              <div>
                <div style={{ fontSize: 13 }}>{s.title}</div>
                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{s.sub}</div>
              </div>
            </li>
          )
        })}
      </ol>

      {error && (
        <div ref={alertRef} tabIndex={-1} className="callout critical" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <div>{error}</div>
        </div>
      )}

      {/* Optional Sample Output Preview */}
      {showSample && (
        <section className="surface-flush">
          <div className="surface-header">
            <div>
              <h2 className="section-title">Sample Scored Output (Top 5 Real Evaluation Alerts)</h2>
              <p className="section-caption">
                Preview of the fields Meridian generates from <span className="mono">test_alerts.parquet</span> before you upload a file
              </p>
            </div>
            <span className="tag tag-neutral mono">Sample · eval data</span>
          </div>
          <div className="table-wrap">
            {loadingSample ? (
              <div style={{ padding: 20 }}><div className="skeleton" style={{ height: 32 }} /></div>
            ) : (
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="num">tx_id</th>
                    <th>Timestamp</th>
                    <th>Sender → Receiver</th>
                    <th>Format</th>
                    <th className="num">USD</th>
                    <th className="num">Risk score</th>
                    <th>Top explanation</th>
                  </tr>
                </thead>
                <tbody>
                  {sampleAlerts.map((a) => (
                    <tr key={a.tx_id}>
                      <td className="num">{a.tx_id}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{a.ts.replace('T', ' ').slice(0, 16)}</td>
                      <td className="mono" style={{ fontSize: 11.5 }}>{a.sender_key} → {a.receiver_key}</td>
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

      {/* STEP 1 — Upload CSV */}
      {currentStep === 1 && (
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
          aria-label="Upload a transaction CSV file"
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault()
              fileRef.current?.click()
            }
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
          <UploadCloud size={30} strokeWidth={1.5} style={{ color: 'var(--accent)' }} aria-hidden="true" />
          <div style={{ fontSize: 16, fontWeight: 500, color: 'var(--text-primary)' }}>
            {uploading ? 'Streaming CSV into local DuckDB staging...' : 'Drop a transaction CSV here, or click to browse'}
          </div>
          <div style={{ fontSize: 13, color: 'var(--text-muted)', maxWidth: '60ch', lineHeight: 1.55 }}>
            Files stay on your machine. Supports up to 3 GB via 4 MB chunked streaming and recognizes IBM AMLSim, SAML-D,
            PaySim, BankSim, Sparkov, or custom banking exports. Unlabeled datasets are fully supported.
          </div>
        </section>
      )}

      {/* STEP 2 — Validate Dataset */}
      {pendingUpload && currentStep === 2 && (
        <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="section-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="section-title">Step 2 · Validation Summary — {pendingUpload.filename}</h2>
              <p className="section-caption">
                Checked the first {pendingUpload.validation.sample_row_count} sample rows locally before running any model
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              <button type="button" className="btn" onClick={resetToUpload}>Cancel</button>
              <button type="button" className="btn btn-primary" onClick={() => setWizardStage('map')}>
                Continue to Mapping
                <ArrowRight size={14} aria-hidden="true" />
              </button>
            </div>
          </div>

          <div className="kpi-strip cols-4">
            <div className="kpi-cell">
              <span className="kpi-label">File size</span>
              <span className="kpi-value" style={{ fontSize: 20 }}>{fmtBytes(pendingUpload.file_size_bytes)}</span>
              <span className="kpi-note">Streamed cleanly</span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Columns detected</span>
              <span className="kpi-value" style={{ fontSize: 20 }}>{pendingUpload.validation.column_count}</span>
              <span className="kpi-note">
                {pendingUpload.validation.duplicate_headers_renamed.length > 0
                  ? `${pendingUpload.validation.duplicate_headers_renamed.length} duplicates renamed`
                  : 'All headers unique'}
              </span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Required auto-match</span>
              <span
                className={`kpi-value ${pendingUpload.validation.required_auto_matched ? 'positive' : ''}`}
                style={{ fontSize: 20, color: pendingUpload.validation.required_auto_matched ? undefined : 'var(--warning)' }}
              >
                {pendingUpload.validation.required_auto_matched ? 'Matched' : 'Review'}
              </span>
              <span className="kpi-note">Sender, receiver, amount, time</span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Labels detected</span>
              <span className="kpi-value" style={{ fontSize: 20 }}>
                {pendingUpload.validation.has_detected_label ? 'Yes' : 'Unlabeled'}
              </span>
              <span className="kpi-note">
                {pendingUpload.validation.has_detected_label ? 'Will report holdout metrics' : 'Rank-budget alert mode'}
              </span>
            </div>
          </div>

          {pendingUpload.validation.warnings.length > 0 ? (
            <div className="callout warning">
              <AlertCircle size={16} aria-hidden="true" />
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <strong>Validation notes to review before mapping:</strong>
                {pendingUpload.validation.warnings.map((w, i) => (
                  <div key={i}>{w}</div>
                ))}
              </div>
            </div>
          ) : (
            <div className="callout positive">
              <CheckCircle2 size={16} aria-hidden="true" />
              <div>No blank cells or duplicate headers were detected in the sample rows. Proceed to confirm column mapping.</div>
            </div>
          )}

          {missingEntries.length > 0 && (
            <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
              <strong>Sample blanks by column:</strong>{' '}
              {missingEntries.map(([col, cnt]) => (
                <span key={col} className="tag tag-warning mono" style={{ marginRight: 6, marginTop: 4 }}>
                  {col}: {cnt}
                </span>
              ))}
            </div>
          )}

          <div className="surface-flush">
            <div className="surface-header">
              <span className="section-title">First 5 Sample Rows</span>
              <span className="tag tag-neutral mono">{pendingUpload.headers.length} columns</span>
            </div>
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

      {/* STEP 3 — Map Columns & Configure Budget */}
      {pendingUpload && currentStep === 3 && (
        <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="section-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="section-title">Step 3 · Map Columns &amp; Configure · {pendingUpload.filename}</h2>
              <p className="section-caption">
                Confirm which CSV column matches each role. Leave optional fields blank if your export does not include them.
              </p>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button type="button" className="btn" onClick={() => setWizardStage('validate')}>
                <ArrowLeft size={14} aria-hidden="true" />
                Back to Validation
              </button>
              <button type="button" className="btn btn-primary" onClick={handleStartJob}>
                <Play size={14} aria-hidden="true" />
                Run Analysis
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

          <div style={{ borderTop: '1px solid var(--border)', paddingTop: 14, maxWidth: 520, display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
              <span style={{ fontWeight: 500, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                Review budget (top % flagged)
                <MetricHint
                  label="Review budget"
                  explanation="Controls how many highest-risk rows are saved into your downloadable alert list. For example, 0.50% flags the top 5 alerts per 1,000 rows."
                />
              </span>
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
              aria-label="Top percentage of transactions to flag"
            />
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
              Lower percentages give smaller, stricter review queues. Higher percentages cast a wider net.
            </span>
          </div>
        </section>
      )}

      {/* STEP 4 & STEP 5 — Active Job Progress & Results */}
      {activeJob && (
        <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div className="section-header" style={{ marginBottom: 0 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <FileSpreadsheet size={16} style={{ color: 'var(--accent)' }} aria-hidden="true" />
              <div>
                <h2 className="section-title">
                  {currentStep === 4 ? 'Step 4 · Analyzing' : 'Step 5 · Results'} — {activeJob.filename}
                </h2>
                <p className="section-caption">
                  {STAGE_LABELS[activeJob.stage] ?? activeJob.stage} · Job <span className="mono">{activeJob.job_id}</span> ·{' '}
                  {fmtBytes(activeJob.file_size_bytes)}
                  {activeJob.rows ? ` · ${fmtInt(activeJob.rows)} cleaned rows` : ''}
                </p>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
              {activeJob.routing && <RouteTag route={activeJob.routing.route} />}
              {activeJob.status === 'completed' && (
                <>
                  <a className="btn btn-sm btn-primary" href={`/api/scorer/jobs/${activeJob.job_id}/download?lane=primary`}>
                    <Download size={13} aria-hidden="true" /> Primary CSV
                  </a>
                  <a className="btn btn-sm" href={`/api/scorer/jobs/${activeJob.job_id}/download?lane=anomaly`}>
                    <Download size={13} aria-hidden="true" /> Anomaly CSV
                  </a>
                </>
              )}
            </div>
          </div>

          <div className="progress-track" role="progressbar" aria-valuenow={activeJob.progress_pct} aria-valuemin={0} aria-valuemax={100}>
            <div className="progress-fill" style={{ width: `${activeJob.progress_pct}%` }} />
          </div>

          {activeJob.status === 'failed' && activeJob.error && (
            <div className="callout critical" role="alert">
              <AlertCircle size={16} aria-hidden="true" />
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
                  <span className="kpi-label">
                    Mean PSI drift
                    <MetricHint
                      label="Mean PSI drift"
                      explanation="Measures how different your file is from the HI-Medium training data. Above 1.5 triggers a safer anomaly lane."
                    />
                  </span>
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
                  <span className="kpi-note">Top {activeJob.top_pct.toFixed(2)}% review budget</span>
                </div>
              </div>

              {(activeJob.routing.warnings?.length ?? 0) > 0 && (
                <div className="callout warning">
                  <AlertCircle size={16} aria-hidden="true" />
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

              <div className="surface-flush">
                <div className="surface-header">
                  <h3 className="section-title">Top 50 Flagged Alerts Preview</h3>
                  <div className="tab-bar" role="tablist" aria-label="Result lane preview">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={previewLane === 'primary'}
                      className={`tab-btn ${previewLane === 'primary' ? 'active' : ''}`}
                      onClick={() => setPreviewLane('primary')}
                    >
                      {previewLane === 'primary' && <span className="tab-active-pill" />}
                      <span>Primary Route</span>
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={previewLane === 'anomaly'}
                      className={`tab-btn ${previewLane === 'anomaly' ? 'active' : ''}`}
                      onClick={() => setPreviewLane('anomaly')}
                    >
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
                                {typeof val === 'number'
                                  ? Number(val).toLocaleString(undefined, { maximumFractionDigits: 4 })
                                  : String(val ?? '')}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <div className="empty-state">No alert rows available for this lane.</div>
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
            <h2 className="section-title">Previous Scoring Jobs (Local SQLite History)</h2>
            <p className="section-caption">Select any job to reopen its routing summary or download alerts</p>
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
                    <div className="empty-state">No uploaded CSV jobs yet. Drop a file above to run the 5-step guided check.</div>
                  </td>
                </tr>
              ) : (
                jobs.map((j) => (
                  <tr
                    key={j.job_id}
                    className="clickable"
                    onClick={() => {
                      setPendingUpload(null)
                      setActiveJob(j)
                    }}
                  >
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
                        {j.status === 'completed' && <CheckCircle2 size={12} style={{ marginRight: 4 }} aria-hidden="true" />}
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
