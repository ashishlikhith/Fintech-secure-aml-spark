import { useEffect, useState } from 'react'
import { ChevronDown, ShieldCheck } from 'lucide-react'
import { api } from '../api'
import type { ModelsResponse } from '../types'

const PROCESS_SECTIONS = [
  {
    id: 'ingest',
    title: '1. Data ingestion & preparation',
    plain:
      'Meridian reads entire transaction CSV files in small 4 MB chunks so large exports up to 3 GB do not overwhelm laptop memory. It flags duplicate column names, removes exact duplicate records, normalizes currencies to USD, and prepares clean Parquet files.',
    tech: 'Single-pass DuckDB SQL deduplication writes ZSTD Parquet (row_group_size=500,000). Duplicate IBM "Account" headers are disambiguated automatically; PaySim leaky balance columns and SAML-D typology strings are isolated/dropped before feature extraction.',
  },
  {
    id: 'features',
    title: '2. Causal feature engineering',
    plain:
      'To spot suspicious patterns honestly, Meridian examines only what happened before each payment — never peeking ahead. It checks repeat loops between pairs, round amounts, structuring bands near $10k, short-term bursts, and rapid inflow-to-outflow pass-through.',
    tech: 'Extracts v1 (42 strictly causal features) + v2 (11 two-hop fan-in, outflow/inflow ratio, and 1h/24h burst concentration features) with ts_prior < ts windowing. For cross-schema transfer, invariant_40f removes 6 schema-locked and 7 simulator-sensitive columns.',
  },
  {
    id: 'models',
    title: '3. Machine learning, routing & alert generation',
    plain:
      'Before scoring any file, Meridian checks whether it resembles the bank-wire dataset the primary model studied. Familiar files use our strongest supervised model; shifted AML files use a de-shortcutted transfer model; one-way card or one-time-sender files use an anomaly detector.',
    tech: 'pipeline/router.py computes mean PSI across 10 universal drift features, single-tx sender sparsity, and sender/receiver overlap without reading target labels. Isolation Forest (iso_weight=0.85, drops constant columns with non-mode < 0.5%) stays isolated in its own lane.',
  },
  {
    id: 'evaluation',
    title: '4. Honest evaluation & alert explanation',
    plain:
      'Simple accuracy looks misleadingly high when laundering is rare (~0.1%). Meridian evaluates strictly on future days the model never saw, reports Precision, Recall, F1, PR-AUC, ROC-AUC, and Confusion Matrices, and attaches explanation bars to each flagged alert.',
    tech: 'Chronological splits (Train Sep 1–11, Val Sep 12–13, Test Normal Sep 14–16, Test Tail Sep 17–28 separated). Per-alert TreeSHAP log-odds contributions come from XGBoost pred_contribs and persist in test_alerts.parquet alongside isotonic calibration.',
  },
]

const METRICS_GLOSSARY = [
  {
    term: 'PR-AUC (Average Precision)',
    plain: 'The headline ranking score when fraud is rare (0.1%). A random model scores 0.001 on HI-Medium; hi_full_v2 scores 0.6354 (630.9× better than guessing).',
  },
  {
    term: 'Precision @ Top 1,000',
    plain: 'If a team can only review the 1,000 riskiest alerts, how many matched positive labels? On HI-Medium, 99.8%–100.0% matched laundering labels.',
  },
  {
    term: 'ROC-AUC',
    plain: 'Odds a random positive transaction ranks above a random normal one. Useful for balance checks, but overly optimistic on tiny fraud rates — always pair with PR-AUC.',
  },
  {
    term: 'PSI (Population Stability Index)',
    plain: 'Measures how far a new CSV drifted from HI-Medium without peeking at labels. Under 0.5 = close match; over 1.5 = severe shift requiring anomaly fallback.',
  },
  {
    term: 'TreeSHAP',
    plain: 'Exact credit assignment showing how each feature moved a single transaction’s risk score. Oxblood bars raise risk; muted green bars lower risk.',
  },
  {
    term: 'Sender/Receiver Overlap',
    plain: 'Share of sending accounts that also receive funds. High overlap means looping bank networks; 0% means one-way card-to-merchant flows.',
  },
]

const LIGHT_SWATCHES = [
  { name: 'Paper White', hex: '#F7F5EF', role: 'Canvas' },
  { name: 'Warm Limestone', hex: '#E9E3D5', role: 'Band surface' },
  { name: 'Deep Mineral Teal', hex: '#173D3A', role: 'Primary accent' },
  { name: 'Forest Charcoal', hex: '#293330', role: 'Primary ink' },
  { name: 'Burnished Copper', hex: '#B46F50', role: 'Secondary' },
  { name: 'Muted Lichen', hex: '#A4A88A', role: 'Supporting' },
]

const DARK_SWATCHES = [
  { name: 'Forest Obsidian', hex: '#151B19', role: 'Canvas' },
  { name: 'Mineral Rail', hex: '#0F1412', role: 'Sidebar' },
  { name: 'Mineral Patina', hex: '#7EB5AC', role: 'Primary accent' },
  { name: 'Warm Chalk', hex: '#EFECE3', role: 'Primary ink' },
  { name: 'Copper Patina', hex: '#D69473', role: 'Secondary' },
  { name: 'Muted Oxblood', hex: '#DA7268', role: 'Critical risk' },
]

export function MethodologyPage() {
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [openTechIds, setOpenTechIds] = useState<Record<string, boolean>>({})

  useEffect(() => {
    api.models().then(setModels).catch(() => {})
  }, [])

  const toggleTech = (id: string) => {
    setOpenTechIds((prev) => ({ ...prev, [id]: !prev[id] }))
  }

  const regEntries = models?.registry?.models ? Object.entries(models.registry.models) : []

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Methodology &amp; Transparency</h1>
          <p className="page-subtitle">
            Plain-English explanations first, expandable technical depth second — covering how Meridian ingests files,
            scores transactions, protects local data, and documents synthetic-dataset limits honestly.
          </p>
        </div>
      </div>

      {/* Pipeline Flow SVG */}
      <section className="surface">
        <div className="section-header">
          <div>
            <h2 className="section-title">End-to-End Architecture</h2>
            <p className="section-caption">Local-first native Python stack — zero Spark cluster required</p>
          </div>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <svg viewBox="0 0 980 120" style={{ width: '100%', minWidth: 720, height: 120, display: 'block' }} role="img" aria-label="Meridian AML pipeline architecture diagram">
            {[
              { x: 10, t: 'Raw CSVs', s: 'Up to 3 GB stream' },
              { x: 175, t: 'DuckDB Ingest', s: 'Dedup + FX USD' },
              { x: 340, t: 'Causal Features', s: 'v1 (42f) + v2 (53f)' },
              { x: 505, t: '4-Way Router', s: 'PSI + Overlap' },
              { x: 670, t: 'Model Lanes', s: 'XGB / Inv / IF' },
              { x: 835, t: 'Analyst UI', s: 'SHAP + SQLite' },
            ].map((b, i) => (
              <g key={b.t}>
                <rect x={b.x} y={24} width={135} height={72} rx={8} fill="var(--bg-canvas)" stroke="var(--border-strong)" strokeWidth="1" />
                <text x={b.x + 67.5} y={54} textAnchor="middle" fontSize="13" fontWeight="600" fill="var(--text-primary)">{b.t}</text>
                <text x={b.x + 67.5} y={76} textAnchor="middle" fontSize="11" fontFamily="var(--font-mono)" fill="var(--text-muted)">{b.s}</text>
                {i < 5 && (
                  <path d={`M ${b.x + 137} 60 L ${b.x + 163} 60`} stroke="var(--accent)" strokeWidth="1.5" markerEnd="url(#arch-arrow)" />
                )}
              </g>
            ))}
            <defs>
              <marker id="arch-arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
                <path d="M0,0 L6,3 L0,6 Z" fill="var(--accent)" />
              </marker>
            </defs>
          </svg>
        </div>
      </section>

      {/* Plain-English First + Expandable Technical Details */}
      <section className="surface-flush">
        <div className="surface-header">
          <div>
            <h2 className="section-title">How the Pipeline Works</h2>
            <p className="section-caption">Expand any row for underlying technical implementation details</p>
          </div>
        </div>
        <div style={{ padding: '0 20px' }}>
          {PROCESS_SECTIONS.map((sec) => {
            const isOpen = Boolean(openTechIds[sec.id])
            return (
              <div key={sec.id} className="accordion-item">
                <div style={{ padding: '18px 0' }}>
                  <h3 style={{ fontSize: 15, fontWeight: 500, color: 'var(--text-primary)', marginBottom: 6 }}>{sec.title}</h3>
                  <p style={{ fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.6, maxWidth: '80ch' }}>{sec.plain}</p>
                  <button
                    type="button"
                    className="btn btn-sm btn-subtle"
                    style={{ marginTop: 10 }}
                    aria-expanded={isOpen}
                    onClick={() => toggleTech(sec.id)}
                  >
                    <span>{isOpen ? 'Hide technical detail' : 'Show technical detail'}</span>
                    <ChevronDown
                      size={14}
                      aria-hidden="true"
                      style={{ transform: isOpen ? 'rotate(180deg)' : 'rotate(0deg)', transition: 'transform 160ms var(--ease-out)' }}
                    />
                  </button>
                  {isOpen && (
                    <div
                      className="mono"
                      style={{
                        marginTop: 10,
                        padding: '12px 14px',
                        borderRadius: 'var(--r-md)',
                        background: 'var(--bg-canvas)',
                        border: '1px solid var(--border)',
                        fontSize: 12.5,
                        color: 'var(--text-primary)',
                        lineHeight: 1.6,
                      }}
                    >
                      {sec.tech}
                    </div>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      </section>

      {/* Plain-English Metrics Glossary */}
      <section>
        <div className="section-header">
          <h2 className="section-title">Plain-English Metric Dictionary</h2>
        </div>
        <div className="grid-3">
          {METRICS_GLOSSARY.map((m) => (
            <div key={m.term} className="surface" style={{ padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: 6 }}>
              <h3 style={{ fontSize: 13.5, fontWeight: 600, color: 'var(--accent)' }}>{m.term}</h3>
              <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.55 }}>{m.plain}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Security, Data Handling & Known Limitations */}
      <section className="grid-2">
        <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <ShieldCheck size={16} style={{ color: 'var(--positive)' }} aria-hidden="true" />
            <h2 className="section-title">Data Handling &amp; Local Security</h2>
          </div>
          <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 7, fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
            <li>Uploaded CSVs, Parquet outputs, DuckDB catalogs, and SQLite notes remain stored locally on the host running FastAPI.</li>
            <li>SQL Explorer allows read-only <span className="mono">SELECT / WITH / EXPLAIN</span> queries only — blocking DDL, DML, and arbitrary file-reading functions.</li>
            <li>Download and preview endpoints confine parquet paths strictly inside <span className="mono">processed/uploads</span> to prevent path traversal.</li>
            <li>Upload filenames are sanitized, non-CSV files are rejected, and streaming enforces a 3 GiB limit.</li>
            <li>All models evaluate strictly without external telemetry or third-party cloud scoring calls.</li>
          </ul>
        </div>

        <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="section-title">Known Synthetic-Data Limitations</h2>
          <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 7, fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
            <li><strong>HI-Medium:</strong> ACH holds 87.3% of positives; all 485,137 cross-currency rows hold 0 positives; Bank 070 hubs hit a hard ROC=0.511 ceiling.</li>
            <li><strong>SAML-D:</strong> In-domain <span className="mono">nat41</span> hits PR=0.9995 due to simulator artifacts (0/1,813 reciprocal, inverted 1-sender receiver sign).</li>
            <li><strong>PaySim:</strong> 99.85% of senders transact once, wiping out sender history; anomaly fallback replaces supervised HI transfer.</li>
            <li><strong>BankSim &amp; Sparkov:</strong> One-way card-to-merchant graphs (0% overlap); active-feature anomaly outperforms blind transfer.</li>
            <li><strong>FinFraud 5M:</strong> Positives sit flat at ~3.59% across all slices (even native precomputed scores reach only PR=0.0442).</li>
          </ul>
        </div>
      </section>

      {/* The Mineral Ledger Dual-Theme Swatch Reference */}
      <section className="grid-2">
        <div className="surface">
          <div className="section-header">
            <h2 className="section-title">Light Theme · Warm Limestone</h2>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
            {LIGHT_SWATCHES.map((s) => (
              <div key={s.name} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ height: 38, borderRadius: 'var(--r-sm)', background: s.hex, border: '1px solid rgba(41,51,48,0.16)' }} />
                <div style={{ fontSize: 12, fontWeight: 500 }}>{s.name}</div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{s.hex} · {s.role}</div>
              </div>
            ))}
          </div>
        </div>
        <div className="surface">
          <div className="section-header">
            <h2 className="section-title">Dark Theme · Forest Obsidian</h2>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
            {DARK_SWATCHES.map((s) => (
              <div key={s.name} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ height: 38, borderRadius: 'var(--r-sm)', background: s.hex, border: '1px solid rgba(239,236,227,0.16)' }} />
                <div style={{ fontSize: 12, fontWeight: 500 }}>{s.name}</div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{s.hex} · {s.role}</div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Model Registry */}
      {regEntries.length > 0 && (
        <section className="surface-flush">
          <div className="surface-header">
            <h2 className="section-title">Portable Model Registry (<span className="mono">artifacts/v2/models/registry.json</span>)</h2>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model Key</th>
                  <th>Portable Path</th>
                  <th className="num">Best Iteration</th>
                  <th className="num">Val PR-AUC</th>
                  <th className="num">Val Threshold</th>
                </tr>
              </thead>
              <tbody>
                {regEntries.map(([key, meta]) => (
                  <tr key={key}>
                    <td className="mono" style={{ fontWeight: 500 }}>{key}</td>
                    <td className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{meta.path}</td>
                    <td className="num">{meta.best_iteration}</td>
                    <td className="num">{meta.val_pr_auc !== undefined ? meta.val_pr_auc.toFixed(4) : '—'}</td>
                    <td className="num">{meta.val_threshold !== undefined ? meta.val_threshold.toFixed(4) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}
