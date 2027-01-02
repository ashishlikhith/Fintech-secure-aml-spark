import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { AlertCircle, ChevronDown, ChevronUp, MessageSquare, Search, X } from 'lucide-react'
import { api, fmtFixed, fmtUsd } from '../api'
import { DispositionTag, RiskTag } from '../components/Badges'
import { EgoGraph, type GraphFilterMode } from '../components/EgoGraph'
import { MetricHint } from '../components/MetricHint'
import { ShapWaterfall } from '../components/ShapWaterfall'
import type { DispositionStatus, GraphNode, InvestigateResponse } from '../types'

function buildCaseStory(data: InvestigateResponse): string {
  const sameBank = data.tx.from_bank === data.tx.to_bank
  const bankPhrase = sameBank ? `within bank ${data.tx.from_bank}` : `from bank ${data.tx.from_bank} to bank ${data.tx.to_bank}`
  const topDriver = data.alert?.top_reasons?.[0]
  const scorePhrase = data.alert
    ? `scored ${data.alert.raw_score.toFixed(4)} (${data.alert.risk_band} band)${topDriver ? `, led by ${topDriver.label.toLowerCase()}` : ''}`
    : 'falls outside the top 30,000 scored alert queue'
  return `${data.tx.sender_key} sent ${fmtUsd(data.tx.amt_usd)} via ${data.tx.pay_fmt} (${data.tx.pay_curr}) to ${data.tx.receiver_key} ${bankPhrase} on ${data.tx.ts.replace('T', ' ').slice(0, 16)}. It ${scorePhrase}.`
}

export function InvestigatePage() {
  const { txId: paramTxId } = useParams<{ txId?: string }>()
  const navigate = useNavigate()

  const [data, setData] = useState<InvestigateResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [query, setQuery] = useState('')
  const [searchResults, setSearchResults] = useState<
    Array<{ tx_id: number; sender_key: string; receiver_key: string; pay_fmt: string; amt_usd: number; raw_score: number; risk_band: string; label: number }>
  >([])
  const [noteBody, setNoteBody] = useState('')
  const [author, setAuthor] = useState('Lead Analyst')
  const [savingNote, setSavingNote] = useState(false)
  const [showFeatures, setShowFeatures] = useState(false)

  const [graphFilter, setGraphFilter] = useState<GraphFilterMode>('all')
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(null)

  useEffect(() => {
    let alive = true
    const load = async () => {
      setLoading(true)
      setError(null)
      setSelectedNode(null)
      try {
        let targetId = paramTxId ? Number(paramTxId) : NaN
        if (!Number.isFinite(targetId)) {
          const top = await api.searchCases('')
          if (alive) setSearchResults(top.results)
          targetId = top.results[0]?.tx_id
        }
        if (!targetId) {
          throw new Error('No transactions found in queue.')
        }
        const res = await api.investigate(targetId)
        if (alive) setData(res)
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err))
      } finally {
        if (alive) setLoading(false)
      }
    }
    load()
    return () => {
      alive = false
    }
  }, [paramTxId])

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault()
    try {
      const res = await api.searchCases(query)
      setSearchResults(res.results)
    } catch {
      // ignore search error
    }
  }

  const handleDisposition = async (next: DispositionStatus) => {
    if (!data) return
    const updated = await api.setDisposition(data.tx.tx_id, next)
    setData({ ...data, disposition: { status: updated.status, updated_at: updated.updated_at } })
  }

  const handleAddNote = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!data || !noteBody.trim()) return
    setSavingNote(true)
    try {
      const note = await api.addNote(data.tx.tx_id, noteBody, author)
      setData({ ...data, notes: [note, ...data.notes] })
      setNoteBody('')
    } finally {
      setSavingNote(false)
    }
  }

  const featureEntries = data
    ? Object.entries(data.features).filter(([k]) => !['tx_id', 'ts', 'label'].includes(k))
    : []

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {data ? `Case Investigation · TX #${data.tx.tx_id}` : 'Case Investigation'}
          </h1>
          <p className="page-subtitle">
            Explore connected accounts, sender/receiver relationships, timeline context, risk explanation bars, and
            persistent analyst case notes.
          </p>
        </div>
        <form onSubmit={handleSearch} style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <div style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
            <Search size={14} style={{ position: 'absolute', left: 10, color: 'var(--text-muted)', pointerEvents: 'none' }} aria-hidden="true" />
            <input
              type="text"
              className="input"
              style={{ paddingLeft: 30, width: 220 }}
              placeholder="Jump to tx_id or account..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Search transaction ID or account"
            />
          </div>
          <button type="submit" className="btn">Find</button>
        </form>
      </div>

      {/* Quick Case Picker */}
      {searchResults.length > 0 && (
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Quick cases:</span>
          {searchResults.slice(0, 6).map((r) => (
            <button
              key={r.tx_id}
              type="button"
              className={`btn btn-sm mono ${data?.tx.tx_id === r.tx_id ? 'btn-primary' : ''}`}
              onClick={() => navigate(`/investigate/${r.tx_id}`)}
            >
              #{r.tx_id} ({r.raw_score.toFixed(2)})
            </button>
          ))}
        </div>
      )}

      {error && (
        <div className="callout critical" role="alert">
          <AlertCircle size={16} aria-hidden="true" />
          <div>{error}</div>
        </div>
      )}

      {loading || !data ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="skeleton" style={{ height: 96 }} />
          <div className="grid-asymmetric">
            <div className="skeleton" style={{ height: 390 }} />
            <div className="skeleton" style={{ height: 390 }} />
          </div>
        </div>
      ) : (
        <>
          {/* Plain-English Transaction Narrative */}
          <div className="callout">
            <AlertCircle size={16} aria-hidden="true" />
            <div>
              <strong style={{ color: 'var(--text-primary)' }}>Plain-English summary: </strong>
              {buildCaseStory(data)}
            </div>
          </div>

          {/* Case Metadata Strip */}
          <section className="kpi-strip cols-5">
            <div className="kpi-cell">
              <span className="kpi-label">Amount (USD)</span>
              <span className="kpi-value">{fmtUsd(data.tx.amt_usd)}</span>
              <span className="kpi-note">{data.tx.pay_fmt} · {data.tx.pay_curr}</span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">
                Model raw score
                <MetricHint
                  label="Model risk score"
                  explanation="Higher scores indicate stronger match to laundering behavior learned from prior HI-Medium transfers."
                />
              </span>
              <span className="kpi-value critical">{data.alert ? fmtFixed(data.alert.raw_score, 4) : '—'}</span>
              <span className="kpi-note">{data.alert ? <RiskTag band={data.alert.risk_band} /> : 'Outside top 30k'}</span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Evaluation label</span>
              <span className={`kpi-value ${data.tx.label === 1 ? 'critical' : 'positive'}`}>
                {data.tx.label === 1 ? 'Positive' : 'Normal'}
              </span>
              <span className="kpi-note">{data.tx.ts.replace('T', ' ')}</span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Network size</span>
              <span className="kpi-value">{data.graph.nodes.length}</span>
              <span className="kpi-note">{data.graph.edges.length} directed links</span>
            </div>
            <div className="kpi-cell">
              <span className="kpi-label">Case disposition</span>
              <div style={{ marginTop: 2 }}>
                <DispositionTag status={data.disposition.status} />
              </div>
              <select
                className="select"
                style={{ height: 28, fontSize: 12, marginTop: 4 }}
                value={data.disposition.status}
                onChange={(e) => handleDisposition(e.target.value as DispositionStatus)}
                aria-label="Update case disposition"
              >
                <option value="new">New</option>
                <option value="reviewing">Reviewing</option>
                <option value="escalated">Escalated</option>
                <option value="sar_filed">SAR Filed</option>
                <option value="cleared">Cleared</option>
              </select>
            </div>
          </section>

          {/* Ego-Network Graph + TreeSHAP Waterfall */}
          <section className="grid-asymmetric">
            <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="section-header" style={{ marginBottom: 0 }}>
                <div>
                  <h2 className="section-title">Connected Accounts Graph</h2>
                  <p className="section-caption">
                    1-hop and 2-hop transfers around <span className="mono">{data.tx.sender_key}</span> &amp;{' '}
                    <span className="mono">{data.tx.receiver_key}</span>. Click any account node or link to inspect.
                  </p>
                </div>
                <div className="tab-bar" role="tablist" aria-label="Graph edge filter">
                  {(
                    [
                      { id: 'all', label: 'All links' },
                      { id: 'positive', label: 'Positive only' },
                      { id: 'hop1', label: '1-hop only' },
                    ] as Array<{ id: GraphFilterMode; label: string }>
                  ).map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      role="tab"
                      aria-selected={graphFilter === f.id}
                      className={`tab-btn ${graphFilter === f.id ? 'active' : ''}`}
                      onClick={() => setGraphFilter(f.id)}
                    >
                      {graphFilter === f.id && <span className="tab-active-pill" />}
                      <span>{f.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              <EgoGraph
                nodes={data.graph.nodes}
                edges={data.graph.edges}
                focusTxId={data.tx.tx_id}
                filterMode={graphFilter}
                selectedNodeId={selectedNode?.id ?? null}
                onSelectNode={setSelectedNode}
                onSelectEdge={(id) => navigate(`/investigate/${id}`)}
              />

              {selectedNode && (
                <div className="node-inspector" role="region" aria-label="Selected account details">
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                    <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>Selected account ({selectedNode.role})</span>
                    <span className="mono" style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{selectedNode.id}</span>
                  </div>
                  <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', alignItems: 'center' }}>
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Bank</div>
                      <div className="mono">{selectedNode.bank}</div>
                    </div>
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Local transfers</div>
                      <div className="mono">{selectedNode.tx_count}</div>
                    </div>
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Local volume</div>
                      <div className="mono">{fmtUsd(selectedNode.total_usd)}</div>
                    </div>
                    <span className={`tag ${selectedNode.has_positive ? 'tag-critical' : 'tag-neutral'}`}>
                      {selectedNode.has_positive ? 'Linked positive' : 'No positive link'}
                    </span>
                    <button type="button" className="btn btn-sm btn-icon" onClick={() => setSelectedNode(null)} aria-label="Clear selected node">
                      <X size={13} aria-hidden="true" />
                    </button>
                  </div>
                </div>
              )}
            </div>

            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    Risk Explanation (TreeSHAP)
                    <MetricHint
                      label="TreeSHAP"
                      explanation="Exact feature-by-feature credit assignment. Oxblood bars pushed this transaction's risk score higher; muted green bars pulled it lower."
                    />
                  </h2>
                  <p className="section-caption">Per-transaction log-odds contribution breakdown</p>
                </div>
              </div>
              <ShapWaterfall reasons={data.alert?.top_reasons ?? []} />
            </div>
          </section>

          {/* Timeline + Persistent Case Notes */}
          <section className="grid-asymmetric">
            <div className="surface-flush">
              <div className="surface-header">
                <div>
                  <h2 className="section-title">Temporal Neighborhood Timeline</h2>
                  <p className="section-caption">20 closest transfers touching sender or receiver</p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th className="num">TX ID</th>
                      <th>Timestamp</th>
                      <th>Direction</th>
                      <th>Format</th>
                      <th className="num">Amount (USD)</th>
                      <th>Label</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.timeline.map((row) => (
                      <tr
                        key={row.tx_id}
                        className={`clickable ${row.is_focus ? 'selected' : ''}`}
                        onClick={() => navigate(`/investigate/${row.tx_id}`)}
                      >
                        <td className="num">{row.tx_id}</td>
                        <td className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                          {row.ts.replace('T', ' ').slice(0, 16)}
                        </td>
                        <td className="mono" style={{ fontSize: 11.5 }}>{row.role.replace('_', ' ')}</td>
                        <td>{row.pay_fmt}</td>
                        <td className="num">{fmtUsd(row.amt_usd)}</td>
                        <td>
                          <span className={`tag ${row.label === 1 ? 'tag-critical' : 'tag-neutral'}`}>
                            {row.label === 1 ? 'Pos' : 'Norm'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="surface">
              <div className="section-header">
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <MessageSquare size={15} strokeWidth={1.6} style={{ color: 'var(--accent)' }} aria-hidden="true" />
                  <h2 className="section-title">Analyst Case Notes</h2>
                </div>
                <span className="tag tag-neutral mono">{data.notes.length}</span>
              </div>

              <form onSubmit={handleAddNote} style={{ display: 'flex', flexDirection: 'column', gap: 10, marginBottom: 16 }}>
                <input
                  type="text"
                  className="input"
                  value={author}
                  onChange={(e) => setAuthor(e.target.value)}
                  placeholder="Analyst name"
                  aria-label="Analyst name"
                />
                <textarea
                  className="textarea"
                  rows={3}
                  value={noteBody}
                  onChange={(e) => setNoteBody(e.target.value)}
                  placeholder="Record rationale, layering evidence, or review narrative..."
                  aria-label="Case note body"
                />
                <button type="submit" className="btn btn-primary" disabled={savingNote || !noteBody.trim()}>
                  {savingNote ? 'Saving...' : 'Save Note to SQLite'}
                </button>
              </form>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {data.notes.length === 0 ? (
                  <div style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>No analyst notes recorded for this case yet.</div>
                ) : (
                  data.notes.map((n) => (
                    <div
                      key={n.id}
                      style={{
                        padding: '10px 12px',
                        borderRadius: 'var(--r-md)',
                        background: 'var(--bg-canvas)',
                        border: '1px solid var(--border)',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: 4,
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--text-muted)' }}>
                        <span style={{ fontWeight: 500, color: 'var(--text-secondary)' }}>{n.author}</span>
                        <span className="mono">{n.created_at.replace('T', ' ').slice(0, 16)}</span>
                      </div>
                      <p style={{ fontSize: 13, color: 'var(--text-primary)', whiteSpace: 'pre-wrap' }}>{n.body}</p>
                    </div>
                  ))
                )}
              </div>
            </div>
          </section>

          {/* Expandable Full Causal Feature Snapshot */}
          <section className="surface-flush">
            <button
              type="button"
              className="surface-header"
              style={{ width: '100%', background: 'transparent', border: 'none', textAlign: 'left' }}
              aria-expanded={showFeatures}
              onClick={() => setShowFeatures((v) => !v)}
            >
              <div>
                <h2 className="section-title">Causal Feature Vector Snapshot ({featureEntries.length} features)</h2>
                <p className="section-caption">Strictly computed from prior transactions only — zero future leakage</p>
              </div>
              {showFeatures ? <ChevronUp size={16} aria-hidden="true" /> : <ChevronDown size={16} aria-hidden="true" />}
            </button>
            {showFeatures && (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fill, minmax(210px, 1fr))',
                  gap: 1,
                  background: 'var(--border)',
                  borderTop: '1px solid var(--border)',
                }}
              >
                {featureEntries.map(([k, v]) => (
                  <div key={k} style={{ background: 'var(--bg-card)', padding: '10px 14px', display: 'flex', flexDirection: 'column', gap: 2 }}>
                    <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{k}</span>
                    <span className="mono" style={{ fontSize: 13, fontWeight: 500 }}>
                      {typeof v === 'number' ? Number(v).toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(v ?? '—')}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      )}
    </>
  )
}
