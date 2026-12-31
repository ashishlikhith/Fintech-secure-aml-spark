import { useEffect, useState } from 'react'
import { api } from '../api'
import type { ModelsResponse } from '../types'

const METRICS_GLOSSARY = [
  {
    term: 'PR-AUC (Average Precision)',
    plain: 'The headline ranking score when fraud is rare (0.1%). A random model scores 0.001 on HI-Medium; hi_full_v2 scores 0.6354 (630.9× better than guessing).',
  },
  {
    term: 'Precision @ Top 1,000',
    plain: 'If an investigation team can only review the 1,000 riskiest alerts, how many are truly laundering? On HI-Medium, 99.8%–100.0% are real positives.',
  },
  {
    term: 'ROC-AUC',
    plain: 'Chance a random positive transaction ranks above a random normal one. Useful for balance checks, but overly optimistic on tiny fraud rates — always pair with PR-AUC.',
  },
  {
    term: 'PSI (Population Stability Index)',
    plain: 'Measures how far a new CSV drifted from HI-Medium without peeking at labels. Under 0.5 = close match; over 1.5 = severe shift requiring anomaly fallback.',
  },
  {
    term: 'TreeSHAP',
    plain: 'Exact mathematical credit assignment for each tree feature on a single transaction. Red bars push risk higher; green bars pull risk lower.',
  },
  {
    term: 'Sender/Receiver Overlap',
    plain: 'Percentage of sending accounts that also receive funds. High overlap means money cycles through accounts (AML layering); 0% means bipartite card-to-merchant traffic.',
  },
]

const LIGHT_SWATCHES = [
  { name: 'Archival Cotton', hex: '#F6F4EF', role: 'Canvas' },
  { name: 'Warm Vellum', hex: '#F0EDE6', role: 'Sidebar' },
  { name: 'Estate Blue', hex: '#1F3A52', role: 'Primary accent' },
  { name: 'Burnished Cognac', hex: '#9A5634', role: 'Secondary' },
  { name: 'Pine Ledger', hex: '#2C6B54', role: 'Positive' },
  { name: 'Oxblood Ink', hex: '#9B2C2C', role: 'Critical' },
]

const DARK_SWATCHES = [
  { name: 'Obsidian Ledger', hex: '#16191D', role: 'Canvas' },
  { name: 'Slate Rail', hex: '#111315', role: 'Sidebar' },
  { name: 'Steel Chambray', hex: '#7BA3C0', role: 'Primary accent' },
  { name: 'Burnished Brass', hex: '#C98E5B', role: 'Secondary' },
  { name: 'Eucalyptus', hex: '#6EA88E', role: 'Positive' },
  { name: 'Dusty Terracotta', hex: '#CC665C', role: 'Critical' },
]

export function MethodologyPage() {
  const [models, setModels] = useState<ModelsResponse | null>(null)

  useEffect(() => {
    api.models().then(setModels).catch(() => {})
  }, [])

  const regEntries = models?.registry?.models ? Object.entries(models.registry.models) : []

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Transparency &amp; Plain-English Guide</h1>
          <p className="page-subtitle">
            How Meridian AML reads full datasets without Spark, guards against data leakage, routes unfamiliar CSVs without
            labels, and documents every synthetic-data limitation honestly.
          </p>
        </div>
      </div>

      {/* Pipeline Flow SVG */}
      <section className="surface">
        <div className="section-header">
          <div>
            <h2 className="section-title">End-to-End Architecture</h2>
            <p className="section-caption">Native Python pipeline — DuckDB + ZSTD Parquet + XGBoost/LightGBM + exact TreeSHAP + SQLite</p>
          </div>
        </div>
        <div style={{ overflowX: 'auto' }}>
          <svg viewBox="0 0 980 120" style={{ width: '100%', minWidth: 720, height: 120, display: 'block' }} role="img" aria-label="Meridian AML architecture diagram">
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

      {/* Leakage Guards & Synthetic Caveats */}
      <section className="grid-2">
        <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="section-title">Strict Leakage Guards</h2>
          <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 7, fontSize: 13, color: 'var(--text-secondary)' }}>
            <li>All rolling windows, counts, and 2-hop pass-through ratios look strictly backwards (<span className="mono">ts_prior &lt; ts</span>).</li>
            <li>PaySim balance columns (<span className="mono">oldbalanceOrg</span>, <span className="mono">newbalanceOrig</span>, <span className="mono">oldbalanceDest</span>, <span className="mono">newbalanceDest</span>) and <span className="mono">isFlaggedFraud</span> are explicitly dropped at ingest.</li>
            <li>SAML-D <span className="mono">Laundering_type</span> is isolated in a sidecar parquet strictly for post-hoc typology auditing.</li>
            <li>Chronological splits only — zero random shuffling, and HI-Medium&apos;s Sep 17–28 collapsed tail never inflates headline metrics.</li>
            <li>The 4-way router never inspects target labels when choosing a model lane.</li>
          </ul>
        </div>

        <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <h2 className="section-title">Known Synthetic-Data Limits</h2>
          <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 7, fontSize: 13, color: 'var(--text-secondary)' }}>
            <li><strong>HI-Medium:</strong> ACH holds 87.3% of positives; all 485,137 cross-currency rows hold 0 positives; Bank 070 hubs hit a hard ROC=0.511 ceiling.</li>
            <li><strong>SAML-D:</strong> In-domain <span className="mono">nat41</span> hits PR=0.9995 due to simulator artifacts (0/1,813 reciprocal, inverted 1-sender receiver sign).</li>
            <li><strong>PaySim:</strong> 99.85% of senders transact once, wiping out sender history; anomaly fallback replaces supervised HI transfer.</li>
            <li><strong>BankSim &amp; Sparkov:</strong> Bipartite card-to-merchant graphs (0% sender/receiver overlap); active-feature anomaly beats blind transfer.</li>
            <li><strong>FinFraud 5M:</strong> Positives sit flat at ~3.59% across all slices (even native precomputed scores reach only PR=0.0442).</li>
          </ul>
        </div>
      </section>

      {/* Pantone Dual-Theme Swatch Reference */}
      <section className="grid-2">
        <div className="surface">
          <div className="section-header">
            <h2 className="section-title">Light Theme · Archival Cotton</h2>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
            {LIGHT_SWATCHES.map((s) => (
              <div key={s.name} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ height: 38, borderRadius: 'var(--r-sm)', background: s.hex, border: '1px solid rgba(28,32,36,0.14)' }} />
                <div style={{ fontSize: 12, fontWeight: 500 }}>{s.name}</div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>{s.hex} · {s.role}</div>
              </div>
            ))}
          </div>
        </div>
        <div className="surface">
          <div className="section-header">
            <h2 className="section-title">Dark Theme · Obsidian Ledger</h2>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
            {DARK_SWATCHES.map((s) => (
              <div key={s.name} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ height: 38, borderRadius: 'var(--r-sm)', background: s.hex, border: '1px solid rgba(235,231,222,0.14)' }} />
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
