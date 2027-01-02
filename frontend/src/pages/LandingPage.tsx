import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  ChevronDown,
  Database,
  FileSpreadsheet,
  GitBranch,
  Moon,
  Sun,
  TrendingUp,
} from 'lucide-react'
import { api, fmtFixed, fmtInt, fmtUsd } from '../api'
import { Reveal, ScrollProgressBar } from '../components/ShowcaseSections'
import type { AlertItem, ModelsResponse, ThemeMode } from '../types'

const EASE: [number, number, number, number] = [0.22, 1, 0.36, 1]

interface LandingPageProps {
  theme: ThemeMode
  onToggleTheme: () => void
}

const PROBLEMS = [
  {
    num: '01',
    problem: 'Millions of transactions to review',
    solution:
      'Streams full files directly on disk with DuckDB so teams analyze every record without sampling away rare laundering trails',
  },
  {
    num: '02',
    problem: 'Suspicious patterns hide inside routine payments',
    solution:
      'Looks for repeat loops, rapid pass-through transfers, structuring bands, and sudden bursts based strictly on past behavior',
  },
  {
    num: '03',
    problem: 'Manual investigations consume analyst hours',
    solution:
      'Replaces blanket rule alerts with ranked risk scores, cutting routine noise by ~99.5% on the primary held-out evaluation period',
  },
  {
    num: '04',
    problem: 'Fragmented tools slow down reviews',
    solution:
      'Unites scoring, alert triage, relationship graphs, SQL checks, and persistent analyst notes in one workspace',
  },
  {
    num: '05',
    problem: 'Unclear priorities create blind spots',
    solution:
      'Pairs every alert with exact reason contributions and routes unfamiliar schemas safely instead of guessing blindly',
  },
]

const WORKFLOW_STEPS = [
  {
    num: '01',
    title: 'Upload transaction data',
    plain:
      'Bring any bank, payment, or simulator CSV — with or without fraud labels, up to 3 GB. Meridian reads files in small chunks so ordinary laptops stay responsive.',
    tech: 'POST /api/scorer/upload streams 4 MiB chunks to local storage and inspects only the header and sample rows.',
  },
  {
    num: '02',
    title: 'Validate and prepare the dataset',
    plain:
      'Meridian checks for blank values, duplicate column names, and date formats, converts currencies to USD where available, and highlights anything unusual before scoring.',
    tech: 'DuckDB canonicalization deduplicates rows, drops known leaky balance columns, and outputs ZSTD Parquet.',
  },
  {
    num: '03',
    title: 'Analyse transaction patterns',
    plain:
      'For each transfer, the system compares how the sender and receiver behaved earlier — frequency, reverse loops, round amounts, and quick pass-through movement.',
    tech: 'Extracts strictly causal v1 (42) + v2 (11 two-hop and burst) features ordered by prior timestamp only.',
  },
  {
    num: '04',
    title: 'Identify and prioritise suspicious activity',
    plain:
      'Before scoring, Meridian checks whether the new file matches what the model studied. It selects the safest model lane and ranks the highest-risk items first.',
    tech: 'Label-free 4-way router inspects PSI drift, unseen formats, single-tx sparsity, and sender/receiver overlap.',
  },
  {
    num: '05',
    title: 'Investigate connected accounts',
    plain:
      'Open any flagged transfer to view the accounts around it, see which past signals pushed its score higher, and record your team’s decision and case notes.',
    tech: 'Bounded temporal ego-network graph, TreeSHAP log-odds breakdown, and SQLite WAL disposition audit trail.',
  },
  {
    num: '06',
    title: 'Explore results and insights',
    plain:
      'Export clean alert CSVs, answer follow-up questions with guided or custom SQL queries, and review honest benchmark reports showing both strengths and limits.',
    tech: 'Read-only DuckDB SQL explorer with validation guards, streamed CSV export, and 6-dataset artifact benchmarks.',
  },
]

const TECHNICAL_ITEMS = [
  {
    id: 'ml',
    title: 'Machine learning & model progression',
    body: 'Compares a traditional cross-bank ACH rule against logistic regression, LightGBM random forest, LightGBM GBDT, XGBoost v1 (42 features), and v2 two-hop/invariant models (53, 47, and 40 features). Trained on full chronological windows without random shuffling or downsampling.',
  },
  {
    id: 'metrics',
    title: 'Precision, recall & why simple accuracy misleads',
    body: 'In HI-Medium, only about 0.11% of transactions are labeled as laundering — so a system that flags nothing appears 99.89% "accurate" while catching zero crime. Meridian highlights Precision (among flagged alerts, how many matched positive labels) and Recall (among all positive labels, how many were caught) alongside PR-AUC and ROC-AUC.',
  },
  {
    id: 'graph',
    title: 'Graph & causal pattern analysis',
    body: 'Computes backward-looking behavioral signals for senders, receivers, and pairs: prior transaction count, 1-hour and 24-hour bursts, reciprocal transfers, structuring bands, and two-hop inflow-to-outflow timing. Case Investigation renders connected accounts interactively when the full transactions database is loaded.',
  },
  {
    id: 'data',
    title: 'Local data processing & SQL exploration',
    body: 'Uses DuckDB and ZSTD Parquet instead of an Apache Spark cluster, keeping operational overhead minimal. Analyst notes, alert statuses, and upload job history persist in local SQLite. The SQL Explorer enforces read-only queries and blocks destructive statements or arbitrary file reads.',
  },
  {
    id: 'limits',
    title: 'Honest limitations & synthetic-data findings',
    body: 'All six evaluation datasets are public benchmarks with known quirks: HI-Medium volume drops sharply from 2022-09-17 (reported separately), SAML-D contains simulator artifacts that inflate in-domain scores, PaySim senders mostly transact once, BankSim and Sparkov are one-way card-to-merchant graphs, and FinFraud5M exhibits flat synthetic label noise. No certifications or customer ROI guarantees are claimed.',
  },
]

export function LandingPage({ theme, onToggleTheme }: LandingPageProps) {
  const [alerts, setAlerts] = useState<AlertItem[]>([])
  const [selectedTx, setSelectedTx] = useState<number | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [stepIdx, setStepIdx] = useState(0)
  const [openTech, setOpenTech] = useState<string | null>('ml')

  useEffect(() => {
    let alive = true
    api
      .alerts({ page: 1, page_size: 10, sort: 'raw_score', order: 'desc' })
      .then((res) => {
        if (!alive) return
        const sample = res.items.slice(0, 4)
        setAlerts(sample)
        if (sample[0]) setSelectedTx(sample[0].tx_id)
      })
      .catch(() => {})
    api
      .models()
      .then((m) => {
        if (alive) setModels(m)
      })
      .catch(() => {})
    return () => {
      alive = false
    }
  }, [])

  const activeAlert = alerts.find((a) => a.tx_id === selectedTx) ?? alerts[0] ?? null
  const activeStep = WORKFLOW_STEPS[stepIdx]
  const totalRows = models?.total_6_dataset_rows ?? 55212727
  const hiV2 = models?.v2_comparison?.hi_medium_v2?.full_53f_normal ?? null

  return (
    <div className="mkt-shell">
      <a href="#hero-main" className="skip-link">
        Skip to main content
      </a>
      <ScrollProgressBar />

      {/* Quiet Editorial Top Navigation */}
      <header className="mkt-nav">
        <div className="mkt-nav-inner">
          <Link to="/" className="mkt-brand" aria-label="Meridian AML">
            <div className="brand-emblem" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                <path
                  d="M2 12L5.8 4L8.6 9.6L11.2 5.4L14 12"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            <span className="brand-title">Meridian AML</span>
          </Link>

          <nav className="mkt-links" aria-label="Page sections">
            <a href="#challenge">Challenge</a>
            <a href="#how-it-works">How it works</a>
            <a href="#capabilities">Capabilities</a>
            <a href="#audiences">For teams</a>
            <a href="#technical">Technical</a>
          </nav>

          <div className="mkt-actions">
            <button
              type="button"
              className="theme-toggle"
              onClick={onToggleTheme}
              aria-label={`Switch to ${theme === 'light' ? 'Obsidian dark' : 'Limestone light'} theme`}
            >
              {theme === 'light' ? <Moon size={14} strokeWidth={1.5} aria-hidden="true" /> : <Sun size={14} strokeWidth={1.5} aria-hidden="true" />}
              <span>{theme === 'light' ? 'Obsidian' : 'Limestone'}</span>
            </button>
            <Link to="/overview" className="btn btn-primary btn-sm">
              Explore platform
            </Link>
          </div>
        </div>
      </header>

      <main id="hero-main">
        {/* ==================================================================
            1. Editorial Hero — Business Value First, Real Coded Preview
            ================================================================== */}
        <section className="mkt-hero">
          <div className="mkt-container">
            <div className="mkt-hero-grid">
              <motion.div
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.45, ease: EASE }}
              >
                <div className="mkt-hero-eyebrow">
                  <span className="mkt-hero-eyebrow-rule" aria-hidden="true" />
                  <span>Financial Crime Intelligence</span>
                </div>
                <h1 className="mkt-h1">See the financial activity that deserves a closer look</h1>
                <p className="mkt-lead">
                  Meridian AML helps financial institutions uncover suspicious transaction patterns, prioritise
                  potential risks, and investigate complex financial activity — turning millions of transactions into
                  clearer, actionable intelligence.
                </p>
                <div className="mkt-cta-row">
                  <Link to="/overview" className="btn btn-primary btn-lg">
                    Explore the Platform
                    <ArrowRight size={16} strokeWidth={1.5} aria-hidden="true" />
                  </Link>
                  <a href="#how-it-works" className="btn btn-lg">
                    See How It Works
                  </a>
                </div>
                <div className="mkt-hero-meta">
                  <div className="mkt-meta-item">
                    <span className="mkt-meta-val">{fmtInt(totalRows)}</span>
                    <span className="mkt-meta-lbl">Evaluation records analysed</span>
                  </div>
                  <div className="mkt-meta-item">
                    <span className="mkt-meta-val">6 datasets</span>
                    <span className="mkt-meta-lbl">Tested across varied schemas</span>
                  </div>
                  <div className="mkt-meta-item">
                    <span className="mkt-meta-val">Up to 3 GB</span>
                    <span className="mkt-meta-lbl">Local CSV upload support</span>
                  </div>
                </div>
              </motion.div>

              {/* Interactive Coded Product Moment using real test_alerts.parquet records */}
              <motion.div
                className="surface-flush"
                initial={{ opacity: 0, y: 16 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.5, delay: 0.08, ease: EASE }}
                aria-label="Interactive transaction intelligence preview"
              >
                <div className="surface-header" style={{ background: 'var(--bg-sidebar)' }}>
                  <div>
                    <div className="section-title">Transaction intelligence preview</div>
                    <div className="section-caption">Select a sample flagged transfer to inspect its flow and explanation</div>
                  </div>
                  <span className="tag tag-neutral mono">Sample · eval data</span>
                </div>

                {/* Transaction flow SVG */}
                <div style={{ padding: '20px 20px 12px', background: 'var(--bg-canvas)', borderBottom: '1px solid var(--border)' }}>
                  {activeAlert ? (
                    <>
                      <svg viewBox="0 0 540 104" style={{ width: '100%', height: 104, display: 'block' }} role="img" aria-label="Selected transfer path from sender to receiver">
                        <line x1="92" y1="52" x2="438" y2="52" stroke="var(--highlight)" strokeWidth="2" strokeDasharray="5 4" />
                        <polygon points="442,52 430,46 430,58" fill="var(--highlight)" />
                        <circle cx="80" cy="52" r="18" fill="var(--accent)" />
                        <text x="80" y="56" textAnchor="middle" fontSize="10" fontFamily="var(--font-mono)" fill="var(--accent-fg)">SRC</text>
                        <text x="80" y="90" textAnchor="middle" fontSize="11" fontFamily="var(--font-mono)" fill="var(--text-secondary)">
                          {activeAlert.sender_key}
                        </text>

                        <rect x="206" y="28" width="128" height="46" rx="8" fill="var(--bg-card)" stroke="var(--border-strong)" />
                        <text x="270" y="47" textAnchor="middle" fontSize="12" fontWeight="500" fontFamily="var(--font-mono)" fill="var(--text-primary)">
                          {fmtUsd(activeAlert.amt_usd)}
                        </text>
                        <text x="270" y="64" textAnchor="middle" fontSize="10.5" fill="var(--text-muted)">
                          {activeAlert.pay_fmt} · {activeAlert.pay_curr}
                        </text>

                        <circle cx="460" cy="52" r="18" fill="var(--bg-card)" stroke="var(--highlight)" strokeWidth="2.5" />
                        <text x="460" y="56" textAnchor="middle" fontSize="10" fontWeight="500" fontFamily="var(--font-mono)" fill="var(--highlight-ink)">DST</text>
                        <text x="460" y="90" textAnchor="middle" fontSize="11" fontFamily="var(--font-mono)" fill="var(--text-secondary)">
                          {activeAlert.receiver_key}
                        </text>
                      </svg>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 8, fontSize: 12.5, gap: 8, flexWrap: 'wrap' }}>
                        <span style={{ color: 'var(--text-secondary)' }}>
                          Primary driver:{' '}
                          <strong style={{ color: 'var(--text-primary)', fontWeight: 500 }}>
                            {activeAlert.top_reasons[0]?.label ?? 'Transfer pattern'}
                          </strong>
                        </span>
                        <span className="tag tag-critical mono">Score {activeAlert.raw_score.toFixed(4)}</span>
                      </div>
                    </>
                  ) : (
                    <div className="empty-state" style={{ padding: 24 }}>Loading real sample records</div>
                  )}
                </div>

                {/* Clickable sample queue */}
                <div>
                  {alerts.map((a) => {
                    const isSel = activeAlert?.tx_id === a.tx_id
                    return (
                      <button
                        key={a.tx_id}
                        type="button"
                        className={`hero-sample-row ${isSel ? 'selected' : ''}`}
                        onClick={() => setSelectedTx(a.tx_id)}
                      >
                        <span className="mono" style={{ color: 'var(--text-muted)' }}>#{a.tx_id}</span>
                        <span className="hero-sample-fmt">
                          {a.pay_fmt} · {a.pay_curr}
                        </span>
                        <span className="mono" style={{ textAlign: 'right' }}>{fmtUsd(a.amt_usd)}</span>
                        <span className="mono" style={{ textAlign: 'right', color: 'var(--critical)', fontWeight: 500 }}>
                          {a.raw_score.toFixed(2)}
                        </span>
                      </button>
                    )
                  })}
                </div>

                <div style={{ padding: '12px 18px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5 }}>
                  <span style={{ color: 'var(--text-muted)' }}>Real HI-Medium evaluation queue (30,000 alerts)</span>
                  <Link
                    to={activeAlert ? `/investigate/${activeAlert.tx_id}` : '/investigate'}
                    style={{ color: 'var(--accent)', fontWeight: 500, display: 'inline-flex', alignItems: 'center', gap: 4 }}
                  >
                    Inspect case <ArrowRight size={13} aria-hidden="true" />
                  </Link>
                </div>
              </motion.div>
            </div>
          </div>
        </section>

        {/* ==================================================================
            2. Problem & Solution (Editorial Hairline Ledger — zero card soup)
            ================================================================== */}
        <section id="challenge" className="mkt-band limestone">
          <div className="mkt-container">
            <Reveal>
              <div className="mkt-sec-head">
                <div>
                  <span className="index-num">01 · The challenge</span>
                  <h2 className="mkt-h2">Financial crime hides in volume, not in single isolated rows</h2>
                </div>
                <p className="mkt-sub">
                  Conventional rulebooks flag too much legitimate business while still missing subtle layering. Meridian
                  structures the workflow so small teams focus attention where evidence actually clusters.
                </p>
              </div>
              <div>
                {PROBLEMS.map((row) => (
                  <div key={row.num} className="ledger-row">
                    <span className="index-num">{row.num}</span>
                    <div className="ledger-problem">{row.problem}</div>
                    <div className="ledger-solution">{row.solution}</div>
                  </div>
                ))}
              </div>
            </Reveal>
          </div>
        </section>

        {/* ==================================================================
            3. Interactive "How It Works" Walkthrough
            ================================================================== */}
        <section id="how-it-works" className="mkt-band paper">
          <div className="mkt-container">
            <Reveal>
              <div className="mkt-sec-head">
                <div>
                  <span className="index-num">02 · How it works</span>
                  <h2 className="mkt-h2">Six clear steps from raw ledger file to defensible case notes</h2>
                </div>
                <p className="mkt-sub">
                  Select each stage to see what happens in plain language alongside the underlying engineering step.
                </p>
              </div>

              <div className="stepper-rail" role="tablist" aria-label="Product workflow steps">
                {WORKFLOW_STEPS.map((s, i) => (
                  <button
                    key={s.num}
                    type="button"
                    role="tab"
                    aria-selected={i === stepIdx}
                    className={`stepper-node ${i === stepIdx ? 'active' : ''}`}
                    onClick={() => setStepIdx(i)}
                  >
                    <span className="stepper-num">{s.num}</span>
                    <span className="stepper-label">{s.title}</span>
                  </button>
                ))}
              </div>

              <AnimatePresence mode="wait">
                <motion.div
                  key={activeStep.num}
                  className="surface grid-asymmetric"
                  style={{ marginTop: 16, padding: 28, gap: 28, alignItems: 'stretch' }}
                  initial={{ opacity: 0, y: 5 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  transition={{ duration: 0.12, ease: EASE }}
                >
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <span className="index-num">Step {activeStep.num} of 06</span>
                    <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 26, fontWeight: 400, letterSpacing: '-0.02em' }}>
                      {activeStep.title}
                    </h3>
                    <p style={{ fontSize: 15, lineHeight: 1.65, color: 'var(--text-secondary)' }}>{activeStep.plain}</p>
                  </div>
                  <div
                    style={{
                      background: 'var(--bg-canvas)',
                      border: '1px solid var(--border)',
                      borderRadius: 'var(--r-md)',
                      padding: 18,
                      display: 'flex',
                      flexDirection: 'column',
                      justifyContent: 'center',
                      gap: 8,
                    }}
                  >
                    <span style={{ fontSize: 11.5, fontWeight: 500, color: 'var(--text-muted)' }}>Under the hood</span>
                    <p className="mono" style={{ fontSize: 12.5, lineHeight: 1.6, color: 'var(--text-primary)' }}>
                      {activeStep.tech}
                    </p>
                  </div>
                </motion.div>
              </AnimatePresence>
            </Reveal>
          </div>
        </section>

        {/* ==================================================================
            4. Seven-Feature Editorial Showcase (varied layouts, no card grid)
            ================================================================== */}
        <section id="capabilities" className="mkt-band limestone">
          <div className="mkt-container">
            <Reveal>
              <div className="mkt-sec-head">
                <div>
                  <span className="index-num">03 · Platform capabilities</span>
                  <h2 className="mkt-h2">Seven focused workspaces inside one calm environment</h2>
                </div>
                <p className="mkt-sub">
                  Every section runs against real evaluation artifacts, DuckDB tables, and persistent local SQLite state.
                </p>
              </div>
            </Reveal>

            {/* Feature 1: Home & Proof */}
            <Reveal>
              <div className="feature-showcase-row">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                    <Activity size={16} strokeWidth={1.5} style={{ color: 'var(--accent)' }} aria-hidden="true" />
                    <span className="index-num">Workspace 01</span>
                  </div>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 28, fontWeight: 400, letterSpacing: '-0.02em' }}>Home &amp; Proof</h3>
                  <p style={{ marginTop: 10, color: 'var(--text-secondary)', fontSize: 15, lineHeight: 1.6 }}>
                    Brings together data quality audits, 28-day traffic trends, channel risk concentration, and the
                    automated router summary across all six benchmark datasets.
                  </p>
                  <div className="feature-meta-grid">
                    <div><div className="feature-meta-dt">Who benefits</div><div className="feature-meta-dd">Risk leaders &amp; reviewers</div></div>
                    <div><div className="feature-meta-dt">Problem solved</div><div className="feature-meta-dd">Separates normal traffic from anomalies</div></div>
                  </div>
                  <div style={{ marginTop: 18 }}>
                    <Link to="/overview" className="btn">Open Home &amp; Proof <ArrowRight size={14} aria-hidden="true" /></Link>
                  </div>
                </div>
                <div className="surface" style={{ padding: 20 }}>
                  <div className="kpi-strip cols-3" style={{ boxShadow: 'none' }}>
                    <div className="kpi-cell"><span className="kpi-label">HI-Medium</span><span className="kpi-value" style={{ fontSize: 20 }}>31.90M</span><span className="kpi-note">0.11% positive</span></div>
                    <div className="kpi-cell"><span className="kpi-label">All 6 sets</span><span className="kpi-value" style={{ fontSize: 20 }}>55.21M</span><span className="kpi-note">Zero sampling</span></div>
                    <div className="kpi-cell"><span className="kpi-label">Dup. removed</span><span className="kpi-value positive" style={{ fontSize: 20 }}>20</span><span className="kpi-note">0 invalid rows</span></div>
                  </div>
                </div>
              </div>
            </Reveal>

            {/* Feature 2: Models & Benchmarks */}
            <Reveal>
              <div className="feature-showcase-row reverse">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                    <TrendingUp size={16} strokeWidth={1.5} style={{ color: 'var(--accent)' }} aria-hidden="true" />
                    <span className="index-num">Workspace 02</span>
                  </div>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 28, fontWeight: 400, letterSpacing: '-0.02em' }}>Models &amp; Benchmarks</h3>
                  <p style={{ marginTop: 10, color: 'var(--text-secondary)', fontSize: 15, lineHeight: 1.6 }}>
                    Side-by-side comparison of rules, linear models, gradient-boosted trees, confusion matrices,
                    slice blind spots, and cross-dataset stress tests with plain-English tooltips on every metric.
                  </p>
                  <div className="feature-meta-grid">
                    <div><div className="feature-meta-dt">Who benefits</div><div className="feature-meta-dd">Data scientists &amp; auditors</div></div>
                    <div><div className="feature-meta-dt">Problem solved</div><div className="feature-meta-dd">Proves accuracy without cherry-picking</div></div>
                  </div>
                  <div style={{ marginTop: 18 }}>
                    <Link to="/models" className="btn">Open Models &amp; Benchmarks <ArrowRight size={14} aria-hidden="true" /></Link>
                  </div>
                </div>
                <div className="surface-flush">
                  <table className="data-table">
                    <thead><tr><th>Model</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th></tr></thead>
                    <tbody>
                      <tr><td className="mono">rule_ach_cross_bank</td><td className="num">0.8%</td><td className="num">84.1%</td><td className="num">0.0152</td></tr>
                      <tr><td className="mono">xgboost_gbdt (v1)</td><td className="num">85.6%</td><td className="num">52.1%</td><td className="num">0.6475</td></tr>
                      <tr className="selected"><td className="mono">hi_full_v2 (53f)</td><td className="num">{hiV2 ? `${(hiV2.precision * 100).toFixed(1)}%` : '85.8%'}</td><td className="num">{hiV2 ? `${(hiV2.recall * 100).toFixed(1)}%` : '52.7%'}</td><td className="num">{hiV2 ? fmtFixed(hiV2.f1, 4) : '0.6528'}</td></tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </Reveal>

            {/* Feature 3: Live CSV Scorer */}
            <Reveal>
              <div className="feature-showcase-row">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                    <FileSpreadsheet size={16} strokeWidth={1.5} style={{ color: 'var(--accent)' }} aria-hidden="true" />
                    <span className="index-num">Workspace 03</span>
                  </div>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 28, fontWeight: 400, letterSpacing: '-0.02em' }}>Live CSV Scorer</h3>
                  <p style={{ marginTop: 10, color: 'var(--text-secondary)', fontSize: 15, lineHeight: 1.6 }}>
                    A guided five-step workflow to upload your own CSV (up to 3 GB), inspect blank values and duplicates,
                    map columns automatically, run the safest routed model, and export prioritized alerts.
                  </p>
                  <div className="feature-meta-grid">
                    <div><div className="feature-meta-dt">Who benefits</div><div className="feature-meta-dd">Analysts &amp; business teams</div></div>
                    <div><div className="feature-meta-dt">Problem solved</div><div className="feature-meta-dd">No engineering scripts required to test files</div></div>
                  </div>
                  <div style={{ marginTop: 18 }}>
                    <Link to="/scorer" className="btn">Open Live CSV Scorer <ArrowRight size={14} aria-hidden="true" /></Link>
                  </div>
                </div>
                <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                  {['1. Upload CSV (streaming 4 MB chunks)', '2. Validate sample quality & blank values', '3. Map columns & review budget', '4. Run routed model analysis', '5. Review & export primary / anomaly CSVs'].map((s, idx) => (
                    <div key={s} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '8px 10px', borderRadius: 'var(--r-md)', background: idx === 2 ? 'var(--accent-soft)' : 'var(--bg-canvas)', border: '1px solid var(--border)', fontSize: 13 }}>
                      <span className="index-num">0{idx + 1}</span>
                      <span>{s.replace(/^\d+\.\s*/, '')}</span>
                    </div>
                  ))}
                </div>
              </div>
            </Reveal>

            {/* Feature 4 & 5: Alert Triage + Case Investigation */}
            <Reveal>
              <div className="feature-showcase-row reverse">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                    <AlertTriangle size={16} strokeWidth={1.5} style={{ color: 'var(--highlight-ink)' }} aria-hidden="true" />
                    <span className="index-num">Workspaces 04 &amp; 05</span>
                  </div>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 28, fontWeight: 400, letterSpacing: '-0.02em' }}>Alert Triage &amp; Case Investigation</h3>
                  <p style={{ marginTop: 10, color: 'var(--text-secondary)', fontSize: 15, lineHeight: 1.6 }}>
                    Filter 30,000 prioritized evaluation alerts with a live cutoff slider, review plain-English risk
                    drivers in a slide-over panel, explore connected account graphs, and save SQLite review notes and
                    dispositions.
                  </p>
                  <div className="feature-meta-grid">
                    <div><div className="feature-meta-dt">Who benefits</div><div className="feature-meta-dd">AML investigators &amp; leads</div></div>
                    <div><div className="feature-meta-dt">Problem solved</div><div className="feature-meta-dd">Turns opaque scores into reviewable evidence</div></div>
                  </div>
                  <div style={{ marginTop: 18, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <Link to="/alerts" className="btn">Alert Triage <ArrowRight size={14} aria-hidden="true" /></Link>
                    <Link to="/investigate" className="btn btn-subtle"><GitBranch size={14} aria-hidden="true" /> Case Investigation</Link>
                  </div>
                </div>
                <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>Example alert status workflow (persisted locally in SQLite)</div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <span className="tag tag-neutral">New</span>
                    <span className="tag tag-accent">Reviewing</span>
                    <span className="tag tag-warning">Escalated</span>
                    <span className="tag tag-critical">SAR Filed</span>
                    <span className="tag tag-positive">Cleared</span>
                  </div>
                  <div style={{ borderTop: '1px solid var(--border)', paddingTop: 12, fontSize: 13, color: 'var(--text-secondary)' }}>
                    Every flagged transfer displays its top contributing factors as horizontal bars — showing whether a
                    signal pushed risk up or lowered it.
                  </div>
                </div>
              </div>
            </Reveal>

            {/* Feature 6 & 7: SQL Explorer + Methodology */}
            <Reveal>
              <div className="feature-showcase-row">
                <div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
                    <Database size={16} strokeWidth={1.5} style={{ color: 'var(--accent)' }} aria-hidden="true" />
                    <span className="index-num">Workspaces 06 &amp; 07</span>
                  </div>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 28, fontWeight: 400, letterSpacing: '-0.02em' }}>SQL Explorer &amp; Methodology</h3>
                  <p style={{ marginTop: 10, color: 'var(--text-secondary)', fontSize: 15, lineHeight: 1.6 }}>
                    Query live DuckDB views using Guided presets (zero SQL required) or Advanced mode with a read-only
                    safety guard, backed by a plain-English Methodology page detailing security, leakage checks, and
                    dataset limitations.
                  </p>
                  <div style={{ marginTop: 18, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <Link to="/sql" className="btn">SQL Explorer <ArrowRight size={14} aria-hidden="true" /></Link>
                    <Link to="/methodology" className="btn btn-subtle"><BookOpen size={14} aria-hidden="true" /> Methodology</Link>
                  </div>
                </div>
                <pre className="code-strip">{`SELECT pay_fmt, tx_count, positives,
       ROUND(rate * 100, 4) AS rate_pct
FROM format_stats
ORDER BY positives DESC;  -- guarded read-only`}</pre>
              </div>
            </Reveal>
          </div>
        </section>

        {/* ==================================================================
            5. Benefits by Audience (Non-Technical vs Technical)
            ================================================================== */}
        <section id="audiences" className="mkt-band paper">
          <div className="mkt-container">
            <Reveal>
              <div className="mkt-sec-head">
                <div>
                  <span className="index-num">04 · Built for two audiences</span>
                  <h2 className="mkt-h2">Plain English for decision-makers. Full rigor for engineers</h2>
                </div>
              </div>

              <div className="grid-2" style={{ gap: 32 }}>
                <div style={{ borderTop: '2px solid var(--accent)', paddingTop: 20, display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 24, fontWeight: 400 }}>Non-technical teams</h3>
                  <p style={{ fontSize: 13.5, color: 'var(--text-muted)' }}>Financial institutions · Compliance managers · Business owners · Risk managers</p>
                  <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 8, color: 'var(--text-secondary)', fontSize: 14.5 }}>
                    <li>See why transactions are prioritised without reading model equations</li>
                    <li>Reduce repetitive first-pass reviews with a live cutoff and workload slider</li>
                    <li>Upload spreadsheets through a guided five-step checklist</li>
                    <li>Keep clear case notes and review statuses in one local audit trail</li>
                  </ul>
                </div>

                <div style={{ borderTop: '2px solid var(--highlight)', paddingTop: 20, display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <h3 style={{ fontFamily: 'var(--font-serif)', fontSize: 24, fontWeight: 400 }}>Technical teams</h3>
                  <p style={{ fontSize: 13.5, color: 'var(--text-muted)' }}>Data scientists · AML analysts · Data engineers · Developers · Investigators</p>
                  <ul style={{ margin: 0, paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 8, color: 'var(--text-secondary)', fontSize: 14.5 }}>
                    <li>Inspect chronological splits, confusion matrices, PR/ROC curves, and calibration</li>
                    <li>Verify strictly causal v1/v2 feature extraction with zero Spark overhead</li>
                    <li>Audit automated PSI drift and sender/receiver overlap routing across 6 datasets</li>
                    <li>Run ad-hoc read-only SQL queries directly against DuckDB and Parquet</li>
                  </ul>
                </div>
              </div>
            </Reveal>
          </div>
        </section>

        {/* ==================================================================
            6. Technical Credibility (Expandable Accordion)
            ================================================================== */}
        <section id="technical" className="mkt-band limestone">
          <div className="mkt-container">
            <Reveal>
              <div className="mkt-sec-head">
                <div>
                  <span className="index-num">05 · Technical credibility</span>
                  <h2 className="mkt-h2">Open methodology — strengths and limitations side by side</h2>
                </div>
                <p className="mkt-sub">
                  Expand any section for verified engineering detail. Every number comes directly from the committed
                  pipeline artifacts.
                </p>
              </div>

              <div>
                {TECHNICAL_ITEMS.map((item) => {
                  const isOpen = openTech === item.id
                  return (
                    <div key={item.id} className="accordion-item">
                      <button
                        type="button"
                        className="accordion-trigger"
                        aria-expanded={isOpen}
                        onClick={() => setOpenTech(isOpen ? null : item.id)}
                      >
                        <span>{item.title}</span>
                        <ChevronDown
                          size={18}
                          strokeWidth={1.5}
                          aria-hidden="true"
                          style={{
                            transform: isOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                            transition: 'transform 180ms var(--ease-out)',
                            flexShrink: 0,
                          }}
                        />
                      </button>
                      <AnimatePresence initial={false}>
                        {isOpen && (
                          <motion.div
                            initial={{ opacity: 0, y: -4 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: -4 }}
                            transition={{ duration: 0.18, ease: EASE }}
                            className="accordion-body"
                          >
                            {item.body}
                          </motion.div>
                        )}
                      </AnimatePresence>
                    </div>
                  )
                })}
              </div>
            </Reveal>
          </div>
        </section>

        {/* ==================================================================
            7. Closing Architectural Mineral Teal CTA Band
            ================================================================== */}
        <section className="mkt-band mineral">
          <div className="mkt-container" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 32, flexWrap: 'wrap' }}>
            <div style={{ maxWidth: 640 }}>
              <span className="mono" style={{ fontSize: 12, color: 'var(--band-dark-muted)' }}>Ready to inspect real evaluation data</span>
              <h2 style={{ fontFamily: 'var(--font-serif)', fontSize: 'clamp(28px, 3.4vw, 40px)', fontWeight: 400, lineHeight: 1.12, letterSpacing: '-0.02em', marginTop: 10 }}>
                Explore all seven workspaces or score your own transaction file
              </h2>
            </div>
            <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
              <Link to="/overview" className="btn btn-lg btn-on-dark">
                Open the Platform
                <ArrowRight size={16} strokeWidth={1.5} aria-hidden="true" />
              </Link>
              <Link to="/scorer" className="btn btn-lg btn-ghost-dark">
                Upload a CSV
              </Link>
            </div>
          </div>
        </section>
      </main>

      <footer className="mkt-footer">
        <div className="mkt-container mkt-footer-grid">
          <div>
            <div className="brand-title" style={{ marginBottom: 6 }}>Meridian AML</div>
            <div>Local-first financial crime analysis built with DuckDB, SQLite, XGBoost, LightGBM, and React.</div>
          </div>
          <div style={{ display: 'flex', gap: 24, flexWrap: 'wrap' }}>
            <Link to="/overview">Home &amp; Proof</Link>
            <Link to="/models">Models &amp; Benchmarks</Link>
            <Link to="/scorer">CSV Scorer</Link>
            <Link to="/alerts">Alert Triage</Link>
            <Link to="/methodology">Methodology</Link>
          </div>
        </div>
      </footer>
    </div>
  )
}
