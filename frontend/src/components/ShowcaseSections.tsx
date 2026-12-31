import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { AnimatePresence, motion, useScroll, useSpring } from 'framer-motion'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Database,
  FileSpreadsheet,
  GitBranch,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react'
import { api, fmtInt } from '../api'
import { RouteTag } from './Badges'
import type { ThresholdPreviewResponse } from '../types'

export type DepthMode = 'plain' | 'technical'

const EASE: [number, number, number, number] = [0.22, 1, 0.36, 1]

export function ScrollProgressBar() {
  const { scrollYProgress } = useScroll()
  const scaleX = useSpring(scrollYProgress, { stiffness: 180, damping: 28, restDelta: 0.001 })
  return (
    <div className="scroll-progress-track" aria-hidden="true">
      <motion.div className="scroll-progress-bar" style={{ scaleX }} />
    </div>
  )
}

export function Reveal({ children, delay = 0 }: { children: ReactNode; delay?: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.12 }}
      transition={{ duration: 0.42, delay, ease: EASE }}
    >
      {children}
    </motion.div>
  )
}

/* ============================================================================
   1. Interactive Alert-Noise & Review-Time Savings Calculator
   ============================================================================ */

export function RoiCalculator({ depth }: { depth: DepthMode }) {
  const [threshold, setThreshold] = useState(0.30735)
  const [minsPerAlert, setMinsPerAlert] = useState(6)
  const [hourlyRate, setHourlyRate] = useState(35)
  const [preview, setPreview] = useState<ThresholdPreviewResponse | null>(null)

  useEffect(() => {
    const t = setTimeout(() => {
      api.thresholdPreview(threshold).then(setPreview).catch(() => {})
    }, 80)
    return () => clearTimeout(t)
  }, [threshold])

  const sel = preview?.selected
  const rule = preview?.baseline_rule
  const rulePerDay = rule?.alerts_per_day ?? 292878.7
  const mlPerDay = sel?.alerts_per_day ?? 1423.5
  const noiseCutPct = rulePerDay > 0 ? Math.max(0, (1 - mlPerDay / rulePerDay) * 100) : 0
  const hoursSavedPerDay = Math.max(0, ((rulePerDay - mlPerDay) * minsPerAlert) / 60)
  const mlHoursPerDay = (mlPerDay * minsPerAlert) / 60
  const ruleHoursPerDay = (rulePerDay * minsPerAlert) / 60
  const usdSavedPerDay = hoursSavedPerDay * hourlyRate

  const barData = [
    { name: 'Legacy Rule', alerts: Math.round(rulePerDay), fill: 'var(--chart-4)' },
    { name: 'Meridian ML', alerts: Math.round(mlPerDay), fill: 'var(--chart-1)' },
  ]

  return (
    <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="section-header" style={{ marginBottom: 0 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <SlidersHorizontal size={16} strokeWidth={1.6} style={{ color: 'var(--accent)' }} />
          <h3 className="section-title">Interactive Alert-Noise &amp; Analyst-Time Calculator</h3>
        </div>
        <span className="tag tag-positive mono">{noiseCutPct.toFixed(2)}% fewer daily alerts</span>
      </div>

      <div className="grid-asymmetric" style={{ gap: 24, alignItems: 'center' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
              <span style={{ color: 'var(--text-secondary)' }}>Meridian score cutoff</span>
              <span className="mono" style={{ fontWeight: 500 }}>
                {threshold.toFixed(3)} {Math.abs(threshold - 0.30735) < 0.01 ? '(best validation F1)' : ''}
              </span>
            </div>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.005}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="range-slider"
              aria-label="Calculator score cutoff"
            />
          </div>

          <div className="grid-2" style={{ gap: 14 }}>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                <span style={{ color: 'var(--text-secondary)' }}>Manual review / alert</span>
                <span className="mono">{minsPerAlert} min</span>
              </div>
              <input
                type="range"
                min={2}
                max={20}
                step={1}
                value={minsPerAlert}
                onChange={(e) => setMinsPerAlert(Number(e.target.value))}
                className="range-slider"
                aria-label="Minutes per manual alert review"
              />
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                <span style={{ color: 'var(--text-secondary)' }}>Analyst review cost</span>
                <span className="mono">${hourlyRate}/hr</span>
              </div>
              <input
                type="range"
                min={15}
                max={150}
                step={5}
                value={hourlyRate}
                onChange={(e) => setHourlyRate(Number(e.target.value))}
                className="range-slider"
                aria-label="Hourly cost per analyst"
              />
            </div>
          </div>

          <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
            {depth === 'plain'
              ? 'Traditional bank rules flag every cross-bank ACH transfer — burying a small team in false alarms. Move the slider to pick your daily workload and see how much first-pass review work Meridian clears before any senior or external compliance review.'
              : 'Linearly interpolated from artifacts/metrics/curves.json (xgboost_gbdt threshold_sweep) evaluated strictly on held-out test_normal (6,883,233 rows, 6,932 positives, Sep 14–16 2022) against rule_ach_cross_bank baseline.'}
          </p>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="kpi-strip cols-3">
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">Meridian / day</span>
              <span className="kpi-value accent" style={{ fontSize: 19 }}>{fmtInt(mlPerDay)}</span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>{mlHoursPerDay.toFixed(0)} hrs/day</span>
            </div>
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">Legacy rule / day</span>
              <span className="kpi-value" style={{ fontSize: 19 }}>{fmtInt(rulePerDay)}</span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>{fmtInt(ruleHoursPerDay)} hrs/day</span>
            </div>
            <div className="kpi-cell" style={{ padding: '12px 14px' }}>
              <span className="kpi-label">Est. saved / day</span>
              <span className="kpi-value positive" style={{ fontSize: 19 }}>${(usdSavedPerDay / 1000).toFixed(1)}k</span>
              <span className="kpi-note mono" style={{ fontSize: 11 }}>{fmtInt(hoursSavedPerDay)} hrs cut</span>
            </div>
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, color: 'var(--text-secondary)', flexWrap: 'wrap', gap: 8 }}>
            <span className="mono">
              Precision: <strong>{sel ? `${(sel.precision * 100).toFixed(1)}%` : '—'}</strong> (vs rule 0.67%)
            </span>
            <span className="mono">
              Recall: <strong>{sel ? `${(sel.recall * 100).toFixed(1)}%` : '—'}</strong>
            </span>
            <span className="mono">
              TP / FP: <strong>{sel ? `${fmtInt(sel.tp)} / ${fmtInt(sel.fp)}` : '—'}</strong>
            </span>
          </div>

          <div style={{ width: '100%', height: 116 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={barData} layout="vertical" margin={{ top: 2, right: 18, left: 6, bottom: 0 }}>
                <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: 'var(--chart-axis)', fontSize: 10.5 }} tickFormatter={(v: number) => (v >= 1000 ? `${Math.round(v / 1000)}k` : String(v))} />
                <YAxis type="category" dataKey="name" width={88} tick={{ fill: 'var(--text-secondary)', fontSize: 11.5 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: unknown) => [fmtInt(Number(v)), 'Alerts / day']} />
                <Bar dataKey="alerts" radius={[0, 4, 4, 0]}>
                  {barData.map((d) => (
                    <Cell key={d.name} fill={d.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  )
}

/* ============================================================================
   2. Interactive 6-Step Pipeline Stepper (Plain English <-> Technical)
   ============================================================================ */

interface StepDef {
  id: string
  num: string
  title: string
  icon: typeof Database
  plainTitle: string
  plainBody: string
  techTitle: string
  techBody: string
  code: string
}

const PIPELINE_STEPS: StepDef[] = [
  {
    id: 'upload',
    num: '01',
    title: 'Raw CSV Stream',
    icon: FileSpreadsheet,
    plainTitle: 'Drop any transaction CSV — up to 3 GB, no engineering team needed',
    plainBody: 'Bring exports from your bank, payment processor, or simulator — labeled or completely unlabeled. Meridian streams the file in small 4 MB chunks so it never crashes your laptop memory.',
    techTitle: 'Chunked streaming ingest & header disambiguation',
    techBody: 'POST /api/scorer/upload streams 4 MiB chunks to data/uploads/<job_id>.csv (3 GiB cap), sniffs delimiter and deduplicates duplicate headers (e.g., IBM dual "Account" columns), then suggests canonical mappings.',
    code: 'chunk_size = 4 * 1024 * 1024  # 4 MiB streaming write\nsuggest_column_map(headers)   # auto-maps IBM / SAML-D / PaySim / BankSim / Sparkov',
  },
  {
    id: 'duckdb',
    num: '02',
    title: 'DuckDB Clean & FX',
    icon: Database,
    plainTitle: 'Cleans duplicates, fixes formats, and converts currencies to USD',
    plainBody: 'Instead of installing a heavy Apache Spark cluster, Meridian uses DuckDB directly on your machine. It deduplicates records, normalizes amounts to USD, and saves compact Parquet files in seconds.',
    techTitle: 'Out-of-core DuckDB -> ZSTD Parquet canonical schema',
    techBody: 'pipeline/ingest.py & adapter.py run single-pass SQL deduplication, enforce non-negative amounts, assign dense account IDs, drop known leaky columns (PaySim balances, SAML-D typology), and write ZSTD Parquet (row_group_size=500,000).',
    code: "COPY (SELECT * FROM numbered ORDER BY tx_id)\nTO 'transactions.parquet' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000);",
  },
  {
    id: 'features',
    num: '03',
    title: 'Causal Features',
    icon: Layers,
    plainTitle: 'Builds smart money-flow clues without ever peeking into the future',
    plainBody: 'For every payment, Meridian checks the account’s past behavior: bursts of transfers in 1h/24h, structuring near $10k, round amounts, back-and-forth loops, and 2-hop pass-through speed.',
    techTitle: 'Strictly causal v1 (42f) + v2 (11 two-hop / burst extras)',
    techBody: 'Every rolling window and graph motif uses strictly prior events (ts_prior < ts). v2 adds 2-hop fan-in, outflow/inflow pass-through ratios, and burst concentration (1h / 24h) while stripping 6 schema-locked + 7 simulator-sensitive columns for invariant_40f.',
    code: 'sender_passthrough_ratio = amt_usd / NULLIF(sender_last_inflow_usd, 0)\n# Zero future leakage: all windows ordered by (ts, tx_id) ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING',
  },
  {
    id: 'router',
    num: '04',
    title: '4-Way Drift Router',
    icon: GitBranch,
    plainTitle: 'Checks if your data actually looks like what the model trained on',
    plainBody: 'Most AI tools blindly guess on unfamiliar spreadsheets and give garbage scores. Meridian measures schema overlap, repeat accounts, and data drift first — without needing labels — then picks the safest model automatically.',
    techTitle: 'Label-free deterministic strategy selection (PSI + overlap)',
    techBody: 'pipeline/router.py inspects 10 universal drift features against HI-Medium train quantiles via PSI plus sender/receiver overlap & single-tx sparsity. Routes to: (1) hi_full_v2, (2) universal_hi_invariant (40f), (3) sparse_anomaly_fallback, or (4) bipartite_or_high_drift_anomaly.',
    code: 'if single_tx_sender_pct >= 75.0:        return "sparse_anomaly_fallback"\nif overlap_pct < 5.0 or mean_psi >= 1.5: return "bipartite_or_high_drift_anomaly"\nif ibm_compatible and mean_psi < 1.0:    return "full_hi_with_specialists"\nreturn "universal_invariant_transfer"',
  },
  {
    id: 'models',
    num: '05',
    title: 'Model Lanes',
    icon: Cpu,
    plainTitle: 'Runs the right specialist lane — never mixing incompatible signals',
    plainBody: 'Familiar bank-wire data gets our top-scoring XGBoost model. Different AML formats get our de-shortcutted invariant model. Card-to-merchant or one-time sender data gets an anomaly detector that strips useless columns.',
    techTitle: 'Separate supervised & active-feature unsupervised lanes',
    techBody: 'Empirical guard: naive 80/20 IF rank-blending hurt SAML-D PR-AUC (0.368 -> 0.101), and naive multi-dataset pooling crashed HI-Medium (0.571 -> 0.0705). Unsupervised Isolation Forest (iso_weight=0.85, drops columns with non-mode < 0.5%) runs in its own clean lane.',
    code: 'hi_full_v2 (53f, 90 trees, lr=0.12)   -> HI PR-AUC 0.6354 | P@1000 99.8%\nuniversal_hi_invariant (40f)           -> SAML-D Structuring recall 16.0% -> 76.7%',
  },
  {
    id: 'output',
    num: '06',
    title: 'TreeSHAP & SQLite UI',
    icon: ShieldCheck,
    plainTitle: 'Explains every single alert in plain bars you can defend & export',
    plainBody: 'No black-box flags. Every alert shows the exact top reasons it was flagged, lets your team mark Reviewing / Escalated / SAR Filed / Cleared with notes, and exports clean CSVs for records or external audit.',
    techTitle: 'Exact pred_contribs TreeSHAP + local WAL SQLite audit state',
    techBody: 'Top 5 log-odds contributions per alert stored in test_alerts.parquet; live DuckDB 1/2-hop ego-network extraction bounded temporally; analyst dispositions, SAR notes, and async upload jobs persist in data/app_state.sqlite.',
    code: 'outputs: routed_alerts.csv + anomaly_lane_alerts.csv\nstate:   case_dispositions, case_notes, upload_jobs (SQLite WAL)',
  },
]

export function PipelineStepper({ depth }: { depth: DepthMode }) {
  const [idx, setIdx] = useState(0)
  const step = PIPELINE_STEPS[idx]

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="stepper-rail" role="tablist" aria-label="Pipeline architecture steps">
        {PIPELINE_STEPS.map((s, i) => {
          const Icon = s.icon
          const active = i === idx
          return (
            <button
              key={s.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`stepper-node ${active ? 'active' : ''}`}
              onClick={() => setIdx(i)}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="stepper-num">{s.num}</span>
                <Icon size={14} strokeWidth={1.6} style={{ color: active ? 'var(--accent)' : 'var(--text-muted)' }} />
              </div>
              <span className="stepper-label">{s.title}</span>
            </button>
          )
        })}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={`${step.id}-${depth}`}
          className="surface"
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -6 }}
          transition={{ duration: 0.2, ease: EASE }}
          style={{ display: 'flex', flexDirection: 'column', gap: 12 }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <span className="tag tag-accent mono">Step {step.num} / 06</span>
              <h3 className="section-title">{depth === 'plain' ? step.plainTitle : step.techTitle}</h3>
            </div>
            <span className="tag tag-neutral">{depth === 'plain' ? 'Plain English' : 'Technical Spec'}</span>
          </div>
          <p style={{ fontSize: 13.5, color: 'var(--text-secondary)', lineHeight: 1.62, maxWidth: '82ch' }}>
            {depth === 'plain' ? step.plainBody : step.techBody}
          </p>
          {depth === 'technical' && <pre className="code-strip">{step.code}</pre>}
        </motion.div>
      </AnimatePresence>
    </div>
  )
}

/* ============================================================================
   3. Interactive "What Happens to MY Data?" 4-Way Router Playground
   ============================================================================ */

interface RouterSimPreset {
  id: string
  label: string
  unseenFmt: number
  singleTx: number
  overlap: number
  psi: number
  hasBanks: boolean
  hasCurr: boolean
  hasLabels: boolean
}

const ROUTER_PRESETS: RouterSimPreset[] = [
  { id: 'hi', label: 'IBM Bank Wires', unseenFmt: 0, singleTx: 28, overlap: 81, psi: 0.35, hasBanks: true, hasCurr: true, hasLabels: true },
  { id: 'samld', label: 'Cross-Border AML', unseenFmt: 36.5, singleTx: 9.5, overlap: 30.6, psi: 0.9, hasBanks: true, hasCurr: true, hasLabels: false },
  { id: 'paysim', label: 'Mobile Money', unseenFmt: 100, singleTx: 99.8, overlap: 0.1, psi: 4.97, hasBanks: false, hasCurr: false, hasLabels: false },
  { id: 'card', label: 'Card -> Merchant', unseenFmt: 100, singleTx: 0, overlap: 0, psi: 1.72, hasBanks: false, hasCurr: false, hasLabels: false },
]

function simulateRouter(p: Omit<RouterSimPreset, 'id' | 'label'>) {
  const warnings: string[] = []
  if (p.psi >= 0.5) warnings.push(`Drift PSI=${p.psi.toFixed(2)} — treat outputs as relative risk ranks, not calibrated probabilities.`)
  if (!p.hasBanks) warnings.push('No bank IDs mapped; cross-bank feature excluded.')
  if (!p.hasCurr) warnings.push('No currency mapped; FX normalization & cross-currency excluded.')

  if (p.singleTx >= 75) {
    warnings.push('One-time senders disable account history. Unsupervised anomaly ensemble protects against negative transfer.')
    return {
      route: 'sparse_anomaly_fallback',
      model: 'unsupervised_ensemble',
      mode: 'Rank Budget (top 0.5%)',
      reason: `${p.singleTx.toFixed(1)}% of senders appear once, disabling sender/pair rolling history.`,
      warnings,
      sample: [
        { tx_id: 904218, ts: '2026-10-14 21:08', amt_usd: 412850, score: 0.9412, lane: 'anomaly_only', note: 'Extreme amount + late burst' },
        { tx_id: 904115, ts: '2026-10-14 20:51', amt_usd: 289400, score: 0.9184, lane: 'anomaly_only', note: 'Receiver fan-in spike (14x)' },
      ],
    }
  }
  if (p.overlap < 5 || p.psi >= 1.5) {
    warnings.push('Bipartite graph or severe drift detected; dead constant columns are auto-dropped before Isolation Forest.')
    return {
      route: 'bipartite_or_high_drift_anomaly',
      model: 'unsupervised_ensemble',
      mode: 'Rank Budget (top 0.5%)',
      reason: p.overlap < 5
        ? `One-way graph (${p.overlap.toFixed(1)}% overlap): senders rarely receive funds, so AML pass-through motifs don't exist.`
        : `Severe feature drift (PSI=${p.psi.toFixed(2)} >= 1.50 vs HI-Medium train).`,
      warnings,
      sample: [
        { tx_id: 148220, ts: '2026-10-14 14:22', amt_usd: 6420, score: 0.9621, lane: 'anomaly_only', note: '19x customer prior mean' },
        { tx_id: 148192, ts: '2026-10-14 14:04', amt_usd: 3890, score: 0.9308, lane: 'anomaly_only', note: 'Burst 1h/24h concentration' },
      ],
    }
  }
  if (p.hasBanks && p.hasCurr && p.unseenFmt < 5 && p.psi < 1.0) {
    return {
      route: 'full_hi_with_specialists',
      model: 'hi_full_v2 (53f)',
      mode: 'Calibrated Cutoff or Budget',
      reason: `Schema matches HI-Medium (${p.unseenFmt.toFixed(1)}% unseen formats, ${p.overlap.toFixed(1)}% overlap, PSI=${p.psi.toFixed(2)}).`,
      warnings,
      sample: [
        { tx_id: 28005632, ts: '2026-10-14 12:54', amt_usd: 12376, score: 0.9999, lane: 'hi_full_v2', note: 'ACH + pair loop + same amt' },
        { tx_id: 25791923, ts: '2026-10-14 09:17', amt_usd: 13305, score: 0.9998, lane: 'hi_full_v2', note: 'ACH + reciprocal + fan-in' },
      ],
    }
  }
  warnings.push('Anomaly lane kept separate so it never dilutes top-ranked invariant transfer precision.')
  return {
    route: 'universal_invariant_transfer',
    model: 'universal_hi_invariant (40f)',
    mode: 'Rank Budget (top 0.25%)',
    reason: `Repeating entities with schema mismatch (${p.unseenFmt.toFixed(1)}% unseen formats, PSI=${p.psi.toFixed(2)}). Drops 6 schema + 7 simulator-sensitive columns.`,
    warnings,
    sample: [
      { tx_id: 7421088, ts: '2026-10-14 16:40', amt_usd: 9480, score: 0.9742, lane: 'invariant_40f', note: 'Structuring band + burst' },
      { tx_id: 7420951, ts: '2026-10-14 16:31', amt_usd: 19240, score: 0.9511, lane: 'invariant_40f', note: '2-hop rapid fan-out' },
    ],
  }
}

export function RouterPlayground({ depth }: { depth: DepthMode }) {
  const [presetId, setPresetId] = useState('samld')
  const [unseenFmt, setUnseenFmt] = useState(36.5)
  const [singleTx, setSingleTx] = useState(9.5)
  const [overlap, setOverlap] = useState(30.6)
  const [psi, setPsi] = useState(0.9)
  const [hasBanks, setHasBanks] = useState(true)
  const [hasCurr, setHasCurr] = useState(true)
  const [hasLabels, setHasLabels] = useState(false)

  const applyPreset = (p: RouterSimPreset) => {
    setPresetId(p.id)
    setUnseenFmt(p.unseenFmt)
    setSingleTx(p.singleTx)
    setOverlap(p.overlap)
    setPsi(p.psi)
    setHasBanks(p.hasBanks)
    setHasCurr(p.hasCurr)
    setHasLabels(p.hasLabels)
  }

  const verdict = useMemo(
    () => simulateRouter({ unseenFmt, singleTx, overlap, psi, hasBanks, hasCurr, hasLabels }),
    [unseenFmt, singleTx, overlap, psi, hasBanks, hasCurr, hasLabels],
  )

  return (
    <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
          {ROUTER_PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`btn btn-sm ${presetId === p.id ? 'btn-primary' : ''}`}
              onClick={() => applyPreset(p)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <span className="tag tag-neutral mono">Exact pipeline/router.py rules</span>
      </div>

      <div className="grid-2" style={{ gap: 24, alignItems: 'start' }}>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12.5 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Unseen payment formats %</span>
              <span className="mono">{unseenFmt.toFixed(1)}%</span>
            </div>
            <input type="range" min={0} max={100} step={0.5} value={unseenFmt} onChange={(e) => { setPresetId('custom'); setUnseenFmt(Number(e.target.value)) }} className="range-slider" />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12.5 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Single-transaction senders %</span>
              <span className="mono">{singleTx.toFixed(1)}%</span>
            </div>
            <input type="range" min={0} max={100} step={0.5} value={singleTx} onChange={(e) => { setPresetId('custom'); setSingleTx(Number(e.target.value)) }} className="range-slider" />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12.5 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Sender/receiver overlap %</span>
              <span className="mono">{overlap.toFixed(1)}%</span>
            </div>
            <input type="range" min={0} max={100} step={0.5} value={overlap} onChange={(e) => { setPresetId('custom'); setOverlap(Number(e.target.value)) }} className="range-slider" />
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 5, fontSize: 12.5 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span>Feature drift (Mean PSI)</span>
              <span className="mono">{psi.toFixed(2)}</span>
            </div>
            <input type="range" min={0} max={6} step={0.05} value={psi} onChange={(e) => { setPresetId('custom'); setPsi(Number(e.target.value)) }} className="range-slider" />
          </label>

          <div style={{ display: 'flex', gap: 16, flexWrap: 'wrap', fontSize: 12.5, paddingTop: 4 }}>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
              <input type="checkbox" checked={hasBanks} onChange={(e) => { setPresetId('custom'); setHasBanks(e.target.checked) }} />
              Has bank IDs
            </label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
              <input type="checkbox" checked={hasCurr} onChange={(e) => { setPresetId('custom'); setHasCurr(e.target.checked) }} />
              Has currency
            </label>
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
              <input type="checkbox" checked={hasLabels} onChange={(e) => { setPresetId('custom'); setHasLabels(e.target.checked) }} />
              Has labels (0/1)
            </label>
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12, minWidth: 0 }}>
          <div style={{ padding: '14px 16px', borderRadius: 'var(--r-md)', border: '1px solid var(--border-strong)', background: 'var(--bg-canvas)', display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>Assigned Route</span>
              <RouteTag route={verdict.route} />
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', gap: 10, fontSize: 13, flexWrap: 'wrap' }}>
              <span className="mono" style={{ fontWeight: 500 }}>{verdict.model}</span>
              <span style={{ color: 'var(--text-secondary)' }}>{verdict.mode}</span>
            </div>
            <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.5 }}>{verdict.reason}</p>
            <div style={{ fontSize: 11.5, color: 'var(--positive)', display: 'flex', alignItems: 'center', gap: 6 }}>
              <CheckCircle2 size={13} />
              {hasLabels ? 'Chronological 80/20 metrics + downloadable CSV alerts' : 'Unlabeled mode: returns top-ranked CSV + separate anomaly lane'}
            </div>
          </div>

          {verdict.warnings.length > 0 && (
            <div className="callout warning" style={{ fontSize: 12, padding: '10px 12px' }}>
              <AlertCircle size={14} />
              <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                {verdict.warnings.map((w, i) => (
                  <div key={i}>{w}</div>
                ))}
              </div>
            </div>
          )}

          <div className="surface-flush">
            <div className="table-wrap">
              <table className="data-table alerts-compact">
                <thead>
                  <tr>
                    <th className="num">tx_id</th>
                    <th className="num">amt_usd</th>
                    <th className="num">score</th>
                    <th>lane</th>
                    <th>{depth === 'plain' ? 'why flagged' : 'top_driver'}</th>
                  </tr>
                </thead>
                <tbody>
                  {verdict.sample.map((s) => (
                    <tr key={s.tx_id}>
                      <td className="num">{s.tx_id}</td>
                      <td className="num">${s.amt_usd.toLocaleString()}</td>
                      <td className="num" style={{ fontWeight: 500 }}>{s.score.toFixed(4)}</td>
                      <td className="mono" style={{ fontSize: 11 }}>{s.lane}</td>
                      <td style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{s.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Illustrative output CSV schema preview (<span className="mono">routed_alerts.csv</span>); actual rows come from your uploaded file on /scorer.
          </span>
        </div>
      </div>
    </div>
  )
}
