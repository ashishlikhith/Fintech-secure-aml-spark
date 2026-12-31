import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertCircle,
  AlertTriangle,
  ArrowDown,
  ArrowRight,
  BookOpen,
  Database,
  FileSpreadsheet,
  GitBranch,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react'
import { api, fmtCompact, fmtFixed, fmtInt, fmtUsd } from '../api'
import { RouteTag } from '../components/Badges'
import {
  PipelineStepper,
  Reveal,
  RoiCalculator,
  RouterPlayground,
  type DepthMode,
} from '../components/ShowcaseSections'
import type { ModelsResponse, OverviewResponse } from '../types'

const EASE: [number, number, number, number] = [0.22, 1, 0.36, 1]

interface Milestone {
  id: string
  stage: string
  label: string
  metric: string
  prValue: number
  plain: string
  tech: string
}

const EVOLUTION_MILESTONES: Milestone[] = [
  {
    id: 'rule',
    stage: '01 · Legacy Rule',
    label: 'ACH + Cross-Bank',
    metric: '0.0067 PR',
    prValue: 0.0067,
    plain: 'Simple rulebooks flood small teams with ~292,879 alerts a day where less than 1 in 100 is real laundering.',
    tech: 'Binary heuristic rule_ach_cross_bank on test_normal (6.88M rows): Precision 0.77%, Recall 84.1%, 754,723 false positives.',
  },
  {
    id: 'linear',
    stage: '02 · Baseline ML',
    label: 'Logistic Regression',
    metric: '0.4641 PR',
    prValue: 0.4641,
    plain: 'Even a lightweight linear model cuts out massive noise and catches 967 real laundering transfers in the top 1,000 alerts.',
    tech: 'Standardized linear baseline on 42 causal features: 460.8x lift over random, ROC-AUC 0.9639, P@1000 = 96.7%.',
  },
  {
    id: 'v1',
    stage: '03 · v1 GBDT',
    label: 'XGBoost (42f)',
    metric: '0.6322 PR',
    prValue: 0.6322,
    plain: 'Non-linear trees spot hidden combinations of bursts, loops, and near-$10k structuring — hitting 100% precision in the top 1,000.',
    tech: 'xgboost_gbdt trained on full 21.1M train rows (zero sampling), isotonic calibration, Brier 0.00051, P@1000 = 100.0%, F1 0.6475.',
  },
  {
    id: 'v2',
    stage: '04 · v2 Two-Hop',
    label: 'hi_full_v2 (53f)',
    metric: '0.6354 PR',
    prValue: 0.6354,
    plain: 'Adding money pass-through ratios and 1h/24h burst concentration improves overall F1 and catches more hidden laundering chains.',
    tech: 'Added 11 strictly causal v2 features (twohop_sender_fanin_prior, outflow/inflow ratio, burst_1h_to_24h): 630.9x lift, F1 0.6528, TP 3,652.',
  },
  {
    id: 'transfer',
    stage: '05 · Transfer Fix',
    label: 'Invariant 40f + Router',
    metric: '76.7% Struct.',
    prValue: 0.368,
    plain: 'When tested on unseen banks (SAML-D), dropping simulator shortcuts jumped Structuring detection from 16% to 76.7% — without retraining.',
    tech: 'Stripped 6 schema + 7 simulator-sensitive columns (PR 0.0465 -> 0.2628 -> 0.3680 on SAML-D); 4-way router sends BankSim/PaySim/Sparkov to active-feature anomaly (BankSim PR 0.5578).',
  },
]

const DATASET_SUMMARIES: Record<string, { plain: string; tech: string }> = {
  'HI-Medium': {
    plain: 'Primary IBM bank-wire dataset. Top model catches 998 of the top 1,000 alerts cleanly.',
    tech: '31.90M rows (test_normal 6.88M). Sep 17-28 tail collapsed to 6,987 rows (58.45% pos) — separated honestly.',
  },
  'SAML-D': {
    plain: 'Different bank format (63.5% match). De-shortcutted model jumps Structuring catch rate 4.8x.',
    tech: 'Zero-shot PR 0.0465 -> 0.3680 (316.4x lift). In-domain nat41 (0.9995) reflects simulator sign inversions.',
  },
  PaySim: {
    plain: 'Mobile-money logs where 99.85% of senders only appear once. Safe anomaly fallback prevents blind errors.',
    tech: 'Drops 28 dead cols + leaky balance columns; unsupervised ROC 0.7611 (in-domain nat37 PR 0.3899).',
  },
  BankSim: {
    plain: 'Daily card-to-merchant data. Auto-router spots one-way flow and beats supervised transfer.',
    tech: '0.0% sender/receiver overlap; active-feature anomaly drops 22 dead cols -> PR 0.5578 (51.6x lift), ROC 0.9896.',
  },
  Sparkov: {
    plain: 'Second-level USD credit-card stream. Safely routed to anomaly ensemble with strong native upside.',
    tech: '0.0% overlap, PSI 1.72; anomaly drops 17 dead cols -> PR 0.0858 (22.2x lift); in-domain nat48 PR 0.9485.',
  },
  FinFraud5M: {
    plain: 'Noisy synthetic stress test confirming our system detects flat labels instead of faking accuracy.',
    tech: 'All positives card_not_present (~3.59% flat across slices); native precomputed scores only PR 0.0442.',
  },
}

export function OverviewPage() {
  const [data, setData] = useState<OverviewResponse | null>(null)
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [depth, setDepth] = useState<DepthMode>('plain')
  const [activeMilestone, setActiveMilestone] = useState('v2')
  const [dailyMetric, setDailyMetric] = useState<'tx_count' | 'positives'>('tx_count')

  useEffect(() => {
    let alive = true
    Promise.all([api.overview(), api.models()])
      .then(([ov, ml]) => {
        if (!alive) return
        setData(ov)
        setModels(ml)
      })
      .catch((err) => {
        if (alive) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      alive = false
    }
  }, [])

  if (error) {
    return (
      <div className="callout critical">
        <AlertCircle size={16} />
        <div>Failed to load showcase metrics: {error}</div>
      </div>
    )
  }

  if (!data || !models) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
        <div className="skeleton" style={{ height: 190 }} />
        <div className="skeleton" style={{ height: 108 }} />
        <div className="skeleton" style={{ height: 280 }} />
      </div>
    )
  }

  const hiV2 = data.headline_models.hi_full_v2
  const hiV1 = data.headline_models.xgboost_v1
  const hiTail = data.headline_models.tail_period
  const totalTx = Number(data.summary.total_rows ?? 31898218)
  const totalPos = Number(data.summary.positives ?? 35230)
  const totalVol = Number(data.summary.total_volume_usd ?? 0)
  const p1000Pct = ((hiV2.p_at_1000 ?? hiV1.precision_recall_at_k?.['1000']?.precision ?? 0.998) as number) * 100

  const selectedMs = EVOLUTION_MILESTONES.find((m) => m.id === activeMilestone) ?? EVOLUTION_MILESTONES[3]
  const evoChartData = [
    { name: 'Rule', pr: 0.0067, fill: 'var(--chart-4)' },
    { name: 'Logistic', pr: 0.4641, fill: 'var(--chart-4)' },
    { name: 'v1 42f', pr: 0.6322, fill: 'var(--chart-2)' },
    { name: 'v2 53f', pr: 0.6354, fill: 'var(--chart-1)' },
    { name: 'SAML-D Inv', pr: 0.368, fill: 'var(--chart-3)' },
    { name: 'BankSim Ano', pr: 0.5578, fill: 'var(--chart-5)' },
  ]

  const formatChartData = data.formats.map((f) => ({
    name: f.pay_fmt,
    positives: f.positives,
    rate_pct: f.rate_pct,
  }))

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--s-10)' }}>
      {/* ====================================================================
          Band 1: Editorial Hero & Purpose
          ==================================================================== */}
      <motion.section
        className="showcase-hero"
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45, ease: EASE }}
      >
        <div>
          <div className="hero-kicker">Anti-Money-Laundering Intelligence · Zero Spark · Zero Sampling</div>
          <h1 className="hero-title">Spot real money laundering. Skip the noisy rulebooks.</h1>
          <p className="hero-desc">
            We built <strong>Meridian AML</strong> so lean fintech and compliance teams can upload up to{' '}
            <strong>3 GB of transaction CSVs</strong>, cut ~99.5% of false alarms automatically, and produce
            audit-ready TreeSHAP evidence — <strong>before</strong> spending money on slow first-pass manual reviews
            or heavy Spark clusters.
          </p>
          <div className="hero-cta-row">
            <Link to="/scorer" className="btn btn-primary">
              <FileSpreadsheet size={15} strokeWidth={1.6} />
              Try Live CSV Scorer
            </Link>
            <Link to="/alerts" className="btn">
              <AlertTriangle size={15} strokeWidth={1.6} />
              Explore 30k Alerts
            </Link>
            <a href="#how-it-works" className="btn btn-subtle">
              See how it works
              <ArrowDown size={14} />
            </a>
          </div>
        </div>

        <aside className="hero-proof-ledger" aria-label="Verified system summary">
          <div className="hero-proof-row">
            <span className="hero-proof-label">Verified rows stress-tested</span>
            <span className="hero-proof-val">{fmtInt(data.total_6_dataset_rows)}</span>
          </div>
          <div className="hero-proof-row">
            <span className="hero-proof-label">Precision in top 1,000 alerts</span>
            <span className="hero-proof-val" style={{ color: 'var(--positive)' }}>{p1000Pct.toFixed(1)}%</span>
          </div>
          <div className="hero-proof-row">
            <span className="hero-proof-label">Lift vs random guessing (HI-Medium)</span>
            <span className="hero-proof-val" style={{ color: 'var(--accent)' }}>630.9×</span>
          </div>
          <div className="hero-proof-row">
            <span className="hero-proof-label">Alert noise cut vs naive rule</span>
            <span className="hero-proof-val" style={{ color: 'var(--positive)' }}>99.51%</span>
          </div>
          <div className="hero-proof-row">
            <span className="hero-proof-label">Infrastructure required</span>
            <span className="hero-proof-val">1 laptop · DuckDB</span>
          </div>
        </aside>
      </motion.section>

      {/* Global Plain English <-> Technical Depth Switch */}
      <div className="depth-bar">
        <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
          <strong style={{ color: 'var(--text-primary)' }}>Reading mode:</strong>{' '}
          {depth === 'plain'
            ? 'Explaining business value, savings, and outputs in plain English.'
            : 'Showing exact model counts, SQL logic, PSI drift rules, and feature engineering details.'}
        </div>
        <div className="tab-bar" role="tablist" aria-label="Explanation depth toggle">
          <button type="button" className={`tab-btn ${depth === 'plain' ? 'active' : ''}`} onClick={() => setDepth('plain')}>
            {depth === 'plain' && <motion.span layoutId="depth-pill" className="tab-active-pill" transition={{ duration: 0.2, ease: EASE }} />}
            <span>Plain English</span>
          </button>
          <button type="button" className={`tab-btn ${depth === 'technical' ? 'active' : ''}`} onClick={() => setDepth('technical')}>
            {depth === 'technical' && <motion.span layoutId="depth-pill" className="tab-active-pill" transition={{ duration: 0.2, ease: EASE }} />}
            <span>Technical Details</span>
          </button>
        </div>
      </div>

      {/* ====================================================================
          Band 2: Headline KPI Hairline Strip
          ==================================================================== */}
      <Reveal>
        <section className="kpi-strip cols-5" aria-label="Headline system metrics">
          <div className="kpi-cell">
            <span className="kpi-label">HI-Medium rows</span>
            <span className="kpi-value">{fmtCompact(totalTx)}</span>
            <span className="kpi-note">{fmtInt(totalPos)} positives ({((totalPos / totalTx) * 100).toFixed(3)}%)</span>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">Total stress-test</span>
            <span className="kpi-value">{fmtCompact(data.total_6_dataset_rows)}</span>
            <span className="kpi-note">{data.dataset_count} datasets · {fmtUsd(totalVol)} HI vol</span>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">hi_full_v2 PR-AUC</span>
            <span className="kpi-value accent">{fmtFixed(hiV2.pr_auc ?? hiV1.pr_auc, 4)}</span>
            <span className="kpi-note">F1 {fmtFixed(hiV2.f1 ?? hiV1.f1, 4)} · ROC {fmtFixed(hiV2.roc_auc ?? hiV1.roc_auc, 4)}</span>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">SAML-D Structuring</span>
            <span className="kpi-value positive">76.7%</span>
            <span className="kpi-note">Up from 16.0% (v1) zero-shot</span>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">Triage Queue Ready</span>
            <span className="kpi-value">{fmtInt(data.alert_queue_size)}</span>
            <span className="kpi-note">Exact TreeSHAP · SQLite state</span>
          </div>
        </section>
      </Reveal>

      {/* ====================================================================
          Band 3: Interactive Alert-Noise & Analyst-Time Calculator
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="savings">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">Why Meridian Exists</div>
              <h2 className="band-title">Do the first-pass work in minutes — not thousands of analyst hours</h2>
              <p className="band-subtitle">
                Meridian doesn&apos;t replace legally required external audits; it eliminates noisy rulebook triage so your
                team only reviews the riskiest transactions with full explainable evidence already attached.
              </p>
            </div>
          </div>
          <RoiCalculator depth={depth} />
        </section>
      </Reveal>

      {/* ====================================================================
          Band 4: Interactive 6-Step Pipeline Stepper
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="how-it-works">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">How It Works</div>
              <h2 className="band-title">From raw CSV upload to audit-ready alerts in 6 transparent steps</h2>
              <p className="band-subtitle">
                Click any stage below — flip the <strong>Plain English / Technical Details</strong> switch above to inspect exact SQL and feature engineering specs.
              </p>
            </div>
          </div>
          <PipelineStepper depth={depth} />
        </section>
      </Reveal>

      {/* ====================================================================
          Band 5: Before -> After Model Evolution
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="evolution">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">How We Improved Accuracy</div>
              <h2 className="band-title">Every jump verified on held-out chronological splits</h2>
              <p className="band-subtitle">
                No black-box tuning or random shuffles. Click any milestone to see exactly what we changed and how much it moved precision.
              </p>
            </div>
            <Link to="/models" className="btn btn-sm">
              Open Full Model Lab
              <ArrowRight size={13} />
            </Link>
          </div>

          <div className="milestone-grid">
            {EVOLUTION_MILESTONES.map((m) => (
              <button
                key={m.id}
                type="button"
                className={`milestone-card ${activeMilestone === m.id ? 'active' : ''}`}
                onClick={() => setActiveMilestone(m.id)}
              >
                <span className="mono" style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>{m.stage}</span>
                <span className="milestone-metric">{m.metric}</span>
                <span style={{ fontSize: 12.5, fontWeight: 500, color: 'var(--text-primary)' }}>{m.label}</span>
              </button>
            ))}
          </div>

          <div className="grid-asymmetric" style={{ alignItems: 'center' }}>
            <div className="surface">
              <div className="section-header">
                <div>
                  <h3 className="section-title">PR-AUC Progression Across Key Experiments</h3>
                  <p className="section-caption">Primary metric for rare laundering (0.1% prevalence — higher is better)</p>
                </div>
              </div>
              <div className="chart-box compact">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={evoChartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" tick={{ fill: 'var(--chart-axis)', fontSize: 11.5 }} />
                    <YAxis domain={[0, 0.75]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} width={38} />
                    <Tooltip formatter={(v: unknown) => [Number(v).toFixed(4), 'PR-AUC']} />
                    <Bar dataKey="pr" radius={[4, 4, 0, 0]}>
                      {evoChartData.map((d) => (
                        <Cell key={d.name} fill={d.fill} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <span className="tag tag-accent mono" style={{ alignSelf: 'flex-start' }}>{selectedMs.stage}</span>
              <h3 className="section-title">{selectedMs.label} — {selectedMs.metric}</h3>
              <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', lineHeight: 1.6 }}>
                {depth === 'plain' ? selectedMs.plain : selectedMs.tech}
              </p>
              <Link to="/models" style={{ fontSize: 12.5, color: 'var(--accent)', fontWeight: 500, display: 'inline-flex', alignItems: 'center', gap: 4, marginTop: 4 }}>
                Compare PR/ROC curves &amp; 17 SAML-D typologies <ArrowRight size={13} />
              </Link>
            </div>
          </div>
        </section>
      </Reveal>

      {/* ====================================================================
          Band 6: Interactive "What Happens to MY Data?" 4-Way Router Playground
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="router-playground">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">What Happens to Your Data</div>
              <h2 className="band-title">Test the 4-way auto-router before you upload a single file</h2>
              <p className="band-subtitle">
                Pick a preset or slide the profile sliders. Watch Meridian automatically choose the safest model, warn about drift, and preview the exact CSV output you&apos;ll receive.
              </p>
            </div>
          </div>
          <RouterPlayground depth={depth} />
        </section>
      </Reveal>

      {/* ====================================================================
          Band 7: All 6 Datasets Stress-Test Showcase (55.2M Rows)
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="datasets">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">Stress-Tested on 6 Independent Datasets</div>
              <h2 className="band-title">{fmtInt(data.total_6_dataset_rows)} rows evaluated — wins and blind spots both shown</h2>
              <p className="band-subtitle">
                We didn&apos;t stop at one easy dataset. We pushed Meridian against 5 unseen schemas covering cross-border wires, mobile money, cards, and synthetic noise.
              </p>
            </div>
            <Link to="/models" className="btn btn-sm">
              Full Stress-Test Table <ArrowRight size={13} />
            </Link>
          </div>

          <div className="dataset-grid">
            {models.six_dataset_table.map((d) => {
              const copy = DATASET_SUMMARIES[d.dataset] ?? { plain: d.role, tech: d.caveat }
              return (
                <article key={d.dataset} className="dataset-card">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                    <h3 style={{ fontSize: 15, fontWeight: 600 }}>{d.dataset}</h3>
                    <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{fmtCompact(d.rows)} rows</span>
                  </div>
                  <RouteTag route={d.routing?.route} />
                  <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5, flex: 1 }}>
                    {depth === 'plain' ? copy.plain : copy.tech}
                  </p>
                  <div className="dataset-stats">
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Routed ZS PR</div>
                      <div className="mono" style={{ fontSize: 14, fontWeight: 500, color: 'var(--accent)' }}>{fmtFixed(d.zero_shot_pr_auc, 4)}</div>
                    </div>
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>In-Domain PR</div>
                      <div className="mono" style={{ fontSize: 14, fontWeight: 500 }}>{fmtFixed(d.in_domain_pr_auc, 4)}</div>
                    </div>
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>PSI Drift</div>
                      <div className="mono" style={{ fontSize: 12.5 }}>{d.mean_psi !== null ? d.mean_psi.toFixed(2) : '—'}</div>
                    </div>
                    <div>
                      <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Overlap %</div>
                      <div className="mono" style={{ fontSize: 12.5 }}>{d.sender_recv_overlap_pct !== null ? `${d.sender_recv_overlap_pct.toFixed(1)}%` : '—'}</div>
                    </div>
                  </div>
                </article>
              )
            })}
          </div>
        </section>
      </Reveal>

      {/* ====================================================================
          Band 8: How to Import Data & Navigate the Workbench
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="quickstart">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">Quick Start Guide</div>
              <h2 className="band-title">How to import your data and use Meridian in 3 steps</h2>
              <p className="band-subtitle">
                Everything runs locally on DuckDB + SQLite so sensitive financial CSVs never leave your machine.
              </p>
            </div>
          </div>

          <div className="grid-3">
            <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <span className="tag tag-accent mono" style={{ alignSelf: 'flex-start' }}>Step 1</span>
              <h3 className="section-title">Upload any CSV (up to 3 GB)</h3>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                Open <strong>Live CSV Scorer</strong> and drop your file. Works with or without fraud labels; requires only sender, receiver, amount, and timestamp/step.
              </p>
            </div>
            <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <span className="tag tag-accent mono" style={{ alignSelf: 'flex-start' }}>Step 2</span>
              <h3 className="section-title">Confirm column map &amp; budget</h3>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                Meridian auto-matches common column names, shows 5 preview rows, and lets you pick what top % of riskiest transfers to review.
              </p>
            </div>
            <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <span className="tag tag-accent mono" style={{ alignSelf: 'flex-start' }}>Step 3</span>
              <h3 className="section-title">Triage, explain &amp; export</h3>
              <p style={{ fontSize: 13, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
                Inspect TreeSHAP reasons, log Reviewing / Escalated / SAR Filed notes in SQLite, and download clean CSV alert lists for your records.
              </p>
            </div>
          </div>

          <div className="grid-3">
            <Link to="/scorer" className="quick-nav-card">
              <FileSpreadsheet size={16} style={{ color: 'var(--accent)' }} />
              <strong style={{ fontSize: 14 }}>Live CSV Scorer</strong>
              <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Upload up to 3 GB, auto-route, download alerts</span>
            </Link>
            <Link to="/alerts" className="quick-nav-card">
              <AlertTriangle size={16} style={{ color: 'var(--highlight)' }} />
              <strong style={{ fontSize: 14 }}>Alert Triage Queue</strong>
              <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>30k SHAP alerts + live threshold slider</span>
            </Link>
            <Link to="/investigate" className="quick-nav-card">
              <GitBranch size={16} style={{ color: 'var(--accent)' }} />
              <strong style={{ fontSize: 14 }}>Case Investigation</strong>
              <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Ego-network graph + TreeSHAP + SQLite notes</span>
            </Link>
            <Link to="/models" className="quick-nav-card">
              <TrendingUp size={16} style={{ color: 'var(--positive)' }} />
              <strong style={{ fontSize: 14 }}>Models &amp; Benchmarks</strong>
              <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>6 datasets, PR/ROC curves, 17 typologies</span>
            </Link>
            <Link to="/sql" className="quick-nav-card">
              <Database size={16} style={{ color: 'var(--accent)' }} />
              <strong style={{ fontSize: 14 }}>DuckDB SQL Explorer</strong>
              <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Read-only ad-hoc queries + CSV export</span>
            </Link>
            <Link to="/methodology" className="quick-nav-card">
              <BookOpen size={16} style={{ color: 'var(--highlight)' }} />
              <strong style={{ fontSize: 14 }}>Methodology &amp; Guide</strong>
              <span style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>Glossary, Pantone swatches, leakage guards</span>
            </Link>
          </div>
        </section>
      </Reveal>

      {/* ====================================================================
          Band 9: Live HI-Medium Telemetry Snapshot
          ==================================================================== */}
      <Reveal>
        <section className="showcase-band" id="telemetry">
          <div className="band-header">
            <div>
              <div className="band-eyebrow">Live Primary Dataset Telemetry</div>
              <h2 className="band-title">HI-Medium 28-day traffic, channel risk &amp; hub context</h2>
              <p className="band-subtitle">
                Daily volume collapses on Sep 17 while positive rate spikes to 58.45% — we always evaluate headline accuracy strictly on Sep 14–16 (tail PR-AUC {fmtFixed(hiTail.pr_auc ?? 0.9869, 4)} reported separately).
              </p>
            </div>
          </div>

          <div className="grid-asymmetric">
            <div className="surface">
              <div className="section-header">
                <div>
                  <h3 className="section-title">Daily Traffic &amp; Laundering Activity</h3>
                  <p className="section-caption">Full 28-day span (Sep 1–28, 2022)</p>
                </div>
                <div className="tab-bar">
                  <button type="button" className={`tab-btn ${dailyMetric === 'tx_count' ? 'active' : ''}`} onClick={() => setDailyMetric('tx_count')}>
                    {dailyMetric === 'tx_count' && <span className="tab-active-pill" />}
                    <span>Volume</span>
                  </button>
                  <button type="button" className={`tab-btn ${dailyMetric === 'positives' ? 'active' : ''}`} onClick={() => setDailyMetric('positives')}>
                    {dailyMetric === 'positives' && <span className="tab-active-pill" />}
                    <span>Positives</span>
                  </button>
                </div>
              </div>
              <div className="chart-box tall">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={data.daily} margin={{ top: 10, right: 12, left: 4, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="date" tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} tickFormatter={(d: string) => d.slice(5)} axisLine={{ stroke: 'var(--border)' }} tickLine={false} />
                    <YAxis tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} tickFormatter={(v: number) => fmtCompact(v)} axisLine={false} tickLine={false} width={54} />
                    <Tooltip formatter={(value: unknown) => [fmtInt(Number(value)), dailyMetric === 'tx_count' ? 'Transactions' : 'Positives']} />
                    <ReferenceLine x="2022-09-17" stroke="var(--highlight)" strokeDasharray="4 4" label={{ value: 'Tail starts', position: 'insideTopRight', fill: 'var(--highlight)', fontSize: 11 }} />
                    <Area
                      type="monotone"
                      dataKey={dailyMetric}
                      stroke={dailyMetric === 'tx_count' ? 'var(--chart-1)' : 'var(--chart-2)'}
                      strokeWidth={2}
                      fill={dailyMetric === 'tx_count' ? 'var(--chart-1)' : 'var(--chart-2)'}
                      fillOpacity={0.12}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="surface">
              <div className="section-header">
                <div>
                  <h3 className="section-title">Channel Concentration</h3>
                  <p className="section-caption">ACH holds 87.3% of labeled positives</p>
                </div>
              </div>
              <div className="chart-box tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={formatChartData} layout="vertical" margin={{ top: 4, right: 18, left: 10, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} tickFormatter={(v: number) => fmtCompact(v)} axisLine={false} tickLine={false} />
                    <YAxis type="category" dataKey="name" width={84} tick={{ fill: 'var(--text-secondary)', fontSize: 12 }} axisLine={false} tickLine={false} />
                    <Tooltip formatter={(v: unknown, _n: unknown, props: any) => [`${fmtInt(Number(v))} (${props.payload.rate_pct.toFixed(3)}%)`, 'Positives']} />
                    <Bar dataKey="positives" radius={[0, 4, 4, 0]}>
                      {formatChartData.map((entry) => (
                        <Cell key={entry.name} fill={entry.name === 'ACH' ? 'var(--chart-2)' : 'var(--chart-1)'} fillOpacity={entry.name === 'ACH' ? 0.92 : 0.72} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </section>
      </Reveal>

      {/* ====================================================================
          Band 10: Honest Transparency Footer
          ==================================================================== */}
      <Reveal>
        <section className="callout positive" style={{ padding: '16px 20px' }}>
          <ShieldCheck size={18} />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <strong>Why honesty sells better than inflated numbers</strong>
            <span style={{ fontSize: 13, lineHeight: 1.55 }}>
              All metrics above come from strictly causal, chronological holdouts with zero future leakage. We explicitly
              dropped <span className="mono">hi_hub_v2</span> (ROC 0.511 ceiling), separated HI-Medium&apos;s Sep 17-28 tail,
              kept anomaly scoring out of top-tail supervised blending (which dropped SAML-D 0.368 to 0.101), flagged SAML-D&apos;s
              in-domain simulator artifacts, and documented FinFraud5M&apos;s flat synthetic label noise.
            </span>
          </div>
        </section>
      </Reveal>
    </div>
  )
}
