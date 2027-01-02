import { useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { AlertCircle } from 'lucide-react'
import { api, fmtCompact, fmtFixed, fmtInt } from '../api'
import { RouteTag } from '../components/Badges'
import { MetricHint } from '../components/MetricHint'
import type { ModelsResponse } from '../types'

type ModelTab = 'hi' | 'slices' | 'six'

interface ConfusionRow {
  name: string
  version: string
  rows: number
  tp: number
  fp: number
  fn: number
  tn: number
  precision: number
  recall: number
  f1: number
  threshold: number | null
}

const CURVE_SERIES: Array<{ key: string; label: string; color: string }> = [
  { key: 'xgboost_gbdt', label: 'XGBoost GBDT', color: 'var(--chart-1)' },
  { key: 'lightgbm_gbdt', label: 'LightGBM GBDT', color: 'var(--chart-2)' },
  { key: 'lightgbm_rf', label: 'LightGBM RF', color: 'var(--chart-3)' },
  { key: 'logistic_regression', label: 'Logistic Reg', color: 'var(--chart-4)' },
  { key: 'rule_ach_cross_bank', label: 'ACH+CrossBank Rule', color: 'var(--chart-5)' },
]

export function ModelsPage() {
  const [data, setData] = useState<ModelsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [tab, setTab] = useState<ModelTab>('six')
  const [sliceDim, setSliceDim] = useState('pay_fmt')
  const [cmModel, setCmModel] = useState('hi_full_v2')

  useEffect(() => {
    let alive = true
    api
      .models()
      .then((res) => {
        if (alive) setData(res)
      })
      .catch((err) => {
        if (alive) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      alive = false
    }
  }, [])

  const prData = useMemo(() => {
    if (!data?.curves) return []
    const steps = Array.from({ length: 51 }, (_, i) => i / 50)
    return steps.map((rec) => {
      const point: Record<string, number> = { recall: Number(rec.toFixed(2)) }
      CURVE_SERIES.forEach((s) => {
        const raw = data.curves[s.key]?.pr_curve ?? []
        if (raw.length === 0) return
        const pts = raw.map((p) =>
          Array.isArray(p) ? { x: Number(p[0]), y: Number(p[1]) } : { x: Number(p.recall), y: Number(p.precision) },
        )
        let best = pts[0]
        let bestDiff = Math.abs(pts[0].x - rec)
        for (const p of pts) {
          const d = Math.abs(p.x - rec)
          if (d < bestDiff) {
            bestDiff = d
            best = p
          }
        }
        if (Number.isFinite(best.y)) point[s.key] = Number(best.y.toFixed(4))
      })
      return point
    })
  }, [data])

  const rocData = useMemo(() => {
    if (!data?.curves) return []
    const steps = Array.from({ length: 51 }, (_, i) => i / 50)
    return steps.map((fpr) => {
      const point: Record<string, number> = { fpr: Number(fpr.toFixed(2)) }
      CURVE_SERIES.forEach((s) => {
        const raw = data.curves[s.key]?.roc_curve ?? []
        if (raw.length === 0) return
        const pts = raw.map((p) =>
          Array.isArray(p) ? { x: Number(p[0]), y: Number(p[1]) } : { x: Number(p.fpr), y: Number(p.tpr) },
        )
        let best = pts[0]
        let bestDiff = Math.abs(pts[0].x - fpr)
        for (const p of pts) {
          const d = Math.abs(p.x - fpr)
          if (d < bestDiff) {
            bestDiff = d
            best = p
          }
        }
        if (Number.isFinite(best.y)) point[s.key] = Number(best.y.toFixed(4))
      })
      return point
    })
  }, [data])

  const calData = useMemo(() => {
    const arr = data?.curves?.xgboost_gbdt?.calibration ?? []
    return arr.map((p) => ({
      pred: Number(p.mean_pred.toFixed(3)),
      actual: Number(p.frac_pos.toFixed(3)),
      count: p.count,
    }))
  }, [data])

  if (error) {
    return (
      <div className="callout critical" role="alert">
        <AlertCircle size={16} aria-hidden="true" />
        <div>Failed to load model benchmarks: {error}</div>
      </div>
    )
  }

  if (!data) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <div className="skeleton" style={{ height: 56, width: '50%' }} />
        <div className="skeleton" style={{ height: 340 }} />
      </div>
    )
  }

  const v2Hi = data.v2_comparison?.hi_medium_v2 ?? {}
  const modelComparisonRows = [
    ...data.summary.models.map((m) => ({
      name: m.model,
      version: 'v1 (42f)',
      pr_auc: m.test_normal?.pr_auc,
      lift: m.test_normal?.pr_auc_lift,
      roc_auc: m.test_normal?.roc_auc,
      f1: m.test_normal?.f1,
      precision: m.test_normal?.precision,
      recall: m.test_normal?.recall,
      p1000: m.test_normal?.precision_recall_at_k?.['1000']?.precision,
    })),
    ...(v2Hi.full_53f_normal
      ? [
          {
            name: 'hi_full_v2',
            version: 'v2 (53f)',
            pr_auc: v2Hi.full_53f_normal.pr_auc,
            lift: v2Hi.full_53f_normal.pr_auc_lift,
            roc_auc: v2Hi.full_53f_normal.roc_auc,
            f1: v2Hi.full_53f_normal.f1,
            precision: v2Hi.full_53f_normal.precision,
            recall: v2Hi.full_53f_normal.recall,
            p1000: v2Hi.full_53f_normal.p_at_1000,
          },
        ]
      : []),
    ...(v2Hi.universal_47f_normal
      ? [
          {
            name: 'universal_hi_v2',
            version: 'v2 (47f)',
            pr_auc: v2Hi.universal_47f_normal.pr_auc,
            lift: v2Hi.universal_47f_normal.pr_auc_lift,
            roc_auc: v2Hi.universal_47f_normal.roc_auc,
            f1: v2Hi.universal_47f_normal.f1,
            precision: v2Hi.universal_47f_normal.precision,
            recall: v2Hi.universal_47f_normal.recall,
            p1000: v2Hi.universal_47f_normal.p_at_1000,
          },
        ]
      : []),
    ...(v2Hi.invariant_40f_normal
      ? [
          {
            name: 'universal_hi_invariant',
            version: 'v2 (40f)',
            pr_auc: v2Hi.invariant_40f_normal.pr_auc,
            lift: v2Hi.invariant_40f_normal.pr_auc_lift,
            roc_auc: v2Hi.invariant_40f_normal.roc_auc,
            f1: v2Hi.invariant_40f_normal.f1,
            precision: v2Hi.invariant_40f_normal.precision,
            recall: v2Hi.invariant_40f_normal.recall,
            p1000: v2Hi.invariant_40f_normal.p_at_1000,
          },
        ]
      : []),
  ]

  // Real Confusion Matrices from summary.json + v2_comparison_report.json
  const confusionModels: ConfusionRow[] = []
  if (v2Hi.full_53f_normal && v2Hi.full_53f_normal.tp !== undefined) {
    const f = v2Hi.full_53f_normal
    const rows = Number(f.rows ?? 6883233)
    const tp = Number(f.tp)
    const fp = Number(f.fp)
    const fn = Number(f.fn)
    confusionModels.push({
      name: 'hi_full_v2',
      version: 'v2 (53f)',
      rows,
      tp,
      fp,
      fn,
      tn: f.tn !== undefined ? Number(f.tn) : rows - tp - fp - fn,
      precision: Number(f.precision ?? 0),
      recall: Number(f.recall ?? 0),
      f1: Number(f.f1 ?? 0),
      threshold: f.threshold !== undefined ? Number(f.threshold) : null,
    })
  }
  data.summary.models.forEach((m) => {
    const t = m.test_normal
    if (!t || t.tp === undefined || t.fp === undefined || t.fn === undefined) return
    const rows = Number(t.rows ?? 6883233)
    const tp = Number(t.tp)
    const fp = Number(t.fp)
    const fn = Number(t.fn)
    confusionModels.push({
      name: m.model,
      version: 'v1 (42f)',
      rows,
      tp,
      fp,
      fn,
      tn: t.tn !== undefined ? Number(t.tn) : rows - tp - fp - fn,
      precision: Number(t.precision ?? 0),
      recall: Number(t.recall ?? 0),
      f1: Number(t.f1 ?? 0),
      threshold: t.threshold !== undefined ? Number(t.threshold) : null,
    })
  })
  const activeCm = confusionModels.find((m) => m.name === cmModel) ?? confusionModels[0] ?? null

  const globalShapTop = data.shap_global.features.slice(0, 14).map((f) => ({
    name: f.label.length > 26 ? `${f.label.slice(0, 24)}..` : f.label,
    fullLabel: f.label,
    shap: f.mean_abs_shap,
  }))

  const sliceKeys = Object.keys(data.slices.slices)
  const sliceRows = data.slices.slices[sliceDim] ?? []

  const sixChartData = data.six_dataset_table.map((d) => ({
    name: d.dataset,
    baseline: d.baseline_v1_pr_auc ?? 0,
    routed: d.zero_shot_pr_auc ?? 0,
    inDomain: d.in_domain_pr_auc ?? 0,
  }))

  const nonAch = v2Hi.non_ach_comparison ?? {}
  const hubComp = v2Hi.hub_comparison ?? {}

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Models &amp; Benchmarks</h1>
          <p className="page-subtitle">
            Honest side-by-side evaluation across rule baselines, v1/v2 machine-learning models, confusion matrices, slice
            blind spots, and {fmtInt(data.total_6_dataset_rows)} rows from 6 public AML and fraud datasets.
          </p>
        </div>
        <div className="tab-bar" role="tablist" aria-label="Model benchmark sections">
          {(
            [
              { id: 'six', label: '6-Dataset Stress Test' },
              { id: 'hi', label: 'HI-Medium v1 & v2' },
              { id: 'slices', label: 'Slices & Blind Spots' },
            ] as Array<{ id: ModelTab; label: string }>
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              className={`tab-btn ${tab === t.id ? 'active' : ''}`}
              onClick={() => setTab(t.id)}
            >
              {tab === t.id && <span className="tab-active-pill" />}
              <span>{t.label}</span>
            </button>
          ))}
        </div>
      </div>

      <section className="kpi-strip cols-4" aria-label="Model upgrade highlights">
        <div className="kpi-cell">
          <span className="kpi-label">
            HI-Medium v2 PR-AUC
            <MetricHint
              label="PR-AUC"
              explanation="Measures how cleanly suspicious transfers rank ahead of routine transfers when laundering is rare (~0.1%). Higher is better."
            />
          </span>
          <span className="kpi-value accent">0.6354</span>
          <span className="kpi-note">630.9× lift · F1 0.6475 → 0.6528</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">
            SAML-D zero-shot
            <MetricHint
              label="Zero-shot transfer"
              explanation="Score on an unseen bank dataset without retraining. Stripping simulator shortcuts raised SAML-D from 0.0465 to 0.3680."
            />
          </span>
          <span className="kpi-value positive">0.3680</span>
          <span className="kpi-note">Up from 0.0465 (7.9× jump)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">
            SAML-D Structuring
            <MetricHint
              label="Recall at top 1%"
              explanation="Share of labeled Structuring transactions captured inside the riskiest 1% of alerts reviewed by analysts."
            />
          </span>
          <span className="kpi-value positive">76.7%</span>
          <span className="kpi-note">Top 1% recall (was 16.0%)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">
            BankSim anomaly
            <MetricHint
              label="Unsupervised anomaly lane"
              explanation="Used when senders never receive funds (one-way card-to-merchant data). Drops dead columns before scoring with Isolation Forest."
            />
          </span>
          <span className="kpi-value">0.5578</span>
          <span className="kpi-note">ROC 0.9896 · drops 22 dead cols</span>
        </div>
      </section>

      {tab === 'hi' && (
        <>
          {/* Model Comparison Table */}
          <section className="surface-flush">
            <div className="surface-header">
              <div>
                <h2 className="section-title">Held-Out Normal Test (Sep 14–16 · 6.88M rows · 6,932 positives)</h2>
                <p className="section-caption">
                  All models trained strictly on Sep 1–11 data and tuned on Sep 12–13 validation. Hover any{' '}
                  <strong>?</strong> icon for plain English.
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Track</th>
                    <th className="num">
                      PR-AUC{' '}
                      <MetricHint
                        label="PR-AUC"
                        explanation="Primary ranking score on imbalanced AML data. Random guessing = 0.001."
                      />
                    </th>
                    <th className="num">
                      Lift{' '}
                      <MetricHint
                        label="Lift over random"
                        explanation="How many times better PR-AUC is compared with flagging transactions randomly."
                      />
                    </th>
                    <th className="num">
                      ROC-AUC{' '}
                      <MetricHint
                        label="ROC-AUC"
                        explanation="Odds a random laundering row scores higher than a random normal row. Always read alongside PR-AUC."
                      />
                    </th>
                    <th className="num">
                      F1{' '}
                      <MetricHint
                        label="F1 Score"
                        explanation="Balanced summary combining Precision and Recall into a single number from 0 to 1."
                      />
                    </th>
                    <th className="num">
                      Precision{' '}
                      <MetricHint
                        label="Precision"
                        explanation="Of the transactions flagged by the model, what percentage matched laundering labels."
                      />
                    </th>
                    <th className="num">
                      Recall{' '}
                      <MetricHint
                        label="Recall"
                        explanation="Of all laundering transactions in the test data, what percentage the model caught."
                      />
                    </th>
                    <th className="num">
                      P@1000{' '}
                      <MetricHint
                        label="Precision at Top 1,000"
                        explanation="If analysts review only the 1,000 highest-risk alerts, how many matched laundering labels."
                      />
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {modelComparisonRows.map((m) => (
                    <tr key={m.name} style={m.name === 'hi_full_v2' ? { background: 'var(--accent-soft)' } : undefined}>
                      <td className="mono" style={{ fontWeight: m.name === 'hi_full_v2' ? 600 : 400 }}>{m.name}</td>
                      <td>
                        <span className={`tag ${m.version.startsWith('v2') ? 'tag-accent' : 'tag-neutral'}`}>{m.version}</span>
                      </td>
                      <td className="num">{fmtFixed(m.pr_auc, 4)}</td>
                      <td className="num">{m.lift ? `${Number(m.lift).toFixed(1)}×` : '—'}</td>
                      <td className="num">{fmtFixed(m.roc_auc, 4)}</td>
                      <td className="num">{fmtFixed(m.f1, 4)}</td>
                      <td className="num">{m.precision !== undefined ? `${(m.precision * 100).toFixed(1)}%` : '—'}</td>
                      <td className="num">{m.recall !== undefined ? `${(m.recall * 100).toFixed(1)}%` : '—'}</td>
                      <td className="num">{m.p1000 !== undefined ? `${(m.p1000 * 100).toFixed(1)}%` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Interactive Real Confusion Matrix */}
          {activeCm && (
            <section className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="section-header" style={{ marginBottom: 0 }}>
                <div>
                  <h2 className="section-title">Confusion Matrix (Real Held-Out Counts)</h2>
                  <p className="section-caption">
                    Exact outcomes on Sep 14–16 test_normal ({fmtInt(activeCm.rows)} transactions) at each model&apos;s validation cutoff
                  </p>
                </div>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 8, fontSize: 12.5 }}>
                  <span style={{ color: 'var(--text-muted)' }}>Inspect model:</span>
                  <select
                    className="select"
                    value={activeCm.name}
                    onChange={(e) => setCmModel(e.target.value)}
                    aria-label="Select model for confusion matrix"
                  >
                    {confusionModels.map((m) => (
                      <option key={m.name} value={m.name}>
                        {m.name} ({m.version})
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="cm-grid" role="table" aria-label={`Confusion matrix for ${activeCm.name}`}>
                <div className="cm-corner" />
                <div className="cm-axis-head">Flagged by model</div>
                <div className="cm-axis-head">Not flagged</div>

                <div className="cm-axis-side">Actually laundering</div>
                <div className="cm-cell tp">
                  <span style={{ fontSize: 11.5, color: 'var(--positive)', fontWeight: 500 }}>True Positive (Caught)</span>
                  <span className="kpi-value positive">{fmtInt(activeCm.tp)}</span>
                  <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Correctly flagged for review</span>
                </div>
                <div className="cm-cell fn">
                  <span style={{ fontSize: 11.5, color: 'var(--critical)', fontWeight: 500 }}>False Negative (Missed)</span>
                  <span className="kpi-value critical">{fmtInt(activeCm.fn)}</span>
                  <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Slipped below cutoff threshold</span>
                </div>

                <div className="cm-axis-side">Actually routine</div>
                <div className="cm-cell fp">
                  <span style={{ fontSize: 11.5, color: 'var(--warning)', fontWeight: 500 }}>False Positive (False alarm)</span>
                  <span className="kpi-value" style={{ color: 'var(--warning)' }}>{fmtInt(activeCm.fp)}</span>
                  <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Flagged but normal in labels</span>
                </div>
                <div className="cm-cell tn">
                  <span style={{ fontSize: 11.5, color: 'var(--text-muted)', fontWeight: 500 }}>True Negative (Cleared)</span>
                  <span className="kpi-value">{fmtInt(activeCm.tn)}</span>
                  <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>Routine transfers left alone</span>
                </div>
              </div>

              <div className="callout">
                <AlertCircle size={15} aria-hidden="true" />
                <span>
                  <strong>In plain words:</strong> Of the{' '}
                  <strong>{fmtInt(activeCm.tp + activeCm.fp)}</strong> transactions flagged by{' '}
                  <span className="mono">{activeCm.name}</span>,{' '}
                  <strong>{(activeCm.precision * 100).toFixed(1)}%</strong> were correctly identified as suspicious
                  according to the evaluation labels. Of all{' '}
                  <strong>{fmtInt(activeCm.tp + activeCm.fn)}</strong> suspicious transactions in that 3-day window, the
                  model caught <strong>{(activeCm.recall * 100).toFixed(1)}%</strong>
                  {activeCm.threshold !== null ? ` (cutoff ${activeCm.threshold.toFixed(4)})` : ''}.
                </span>
              </div>
            </section>
          )}

          {/* PR & ROC Curves */}
          <section className="grid-2">
            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title">Precision-Recall Curves</h2>
                  <p className="section-caption">Primary metric at 0.10% prevalence (higher and further right wins)</p>
                </div>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={prData} margin={{ top: 6, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="recall" tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} label={{ value: 'Recall', position: 'insideBottomRight', offset: -2, fill: 'var(--chart-axis)', fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} width={36} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11.5 }} />
                    {CURVE_SERIES.map((s) => (
                      <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={s.key === 'xgboost_gbdt' ? 2.2 : 1.5} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title">ROC Curves</h2>
                  <p className="section-caption">True positive rate vs false positive rate across all cutoffs</p>
                </div>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rocData} margin={{ top: 6, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="fpr" tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} width={36} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11.5 }} />
                    {CURVE_SERIES.map((s) => (
                      <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={s.key === 'xgboost_gbdt' ? 2.2 : 1.5} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Global TreeSHAP & Calibration */}
          <section className="grid-asymmetric">
            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title">Global TreeSHAP Importance (Top 14 Features)</h2>
                  <p className="section-caption">
                    Mean |SHAP| over {fmtInt(data.shap_global.sample_rows)} held-out rows ({fmtInt(data.shap_global.sample_positives)} pos)
                  </p>
                </div>
              </div>
              <div className="chart-box tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={globalShapTop} layout="vertical" margin={{ top: 4, right: 18, left: 10, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} />
                    <YAxis type="category" dataKey="name" width={175} tick={{ fill: 'var(--text-secondary)', fontSize: 11.5 }} />
                    <Tooltip formatter={(v: unknown) => [Number(v).toFixed(4), 'Mean |SHAP|']} />
                    <Bar dataKey="shap" fill="var(--chart-1)" radius={[0, 3, 3, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title">Probability Calibration</h2>
                  <p className="section-caption">XGBoost isotonic reliability vs diagonal</p>
                </div>
              </div>
              <div className="chart-box tall">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={calData} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" />
                    <XAxis dataKey="pred" type="number" domain={[0, 1]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} />
                    <YAxis domain={[0, 1]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} width={36} />
                    <Tooltip />
                    <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--chart-axis)" strokeDasharray="4 4" />
                    <Line type="monotone" dataKey="actual" name="Observed positive rate" stroke="var(--chart-2)" strokeWidth={2} dot={{ r: 3.5 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>
        </>
      )}

      {tab === 'slices' && (
        <>
          <section className="grid-2">
            <div className="callout positive">
              <AlertCircle size={16} aria-hidden="true" />
              <div>
                <strong>Non-ACH Specialist (<span className="mono">hi_non_ach_v2</span>):</strong> Kept as a separate optional lane because non-ACH positives
                sit near 0.017%. Specialist raises PR-AUC from near-zero to{' '}
                <span className="mono">{fmtFixed(nonAch.specialist?.pr_auc ?? 0.00427, 5)}</span> (ROC{' '}
                <span className="mono">{fmtFixed(nonAch.specialist?.roc_auc ?? 0.945, 3)}</span>, ~24.6× lift) without hurting ACH precision.
              </div>
            </div>
            <div className="callout warning">
              <AlertCircle size={16} aria-hidden="true" />
              <div>
                <strong>Hub Specialist (<span className="mono">hi_hub_v2</span>) — Dropped from Routing:</strong> High-volume hubs like Bank 070 hit a hard
                information ceiling (ROC <span className="mono">{fmtFixed(hubComp.specialist?.roc_auc ?? 0.511, 3)}</span>, 1.0× lift).
                Excluded from active alerting to prevent false-positive spikes.
              </div>
            </div>
          </section>

          <section className="surface-flush">
            <div className="surface-header">
              <div>
                <h2 className="section-title">Performance Breakdown by Slice</h2>
                <p className="section-caption">Shows where headline precision comes from and which segments remain blind spots</p>
              </div>
              <div className="tab-bar" role="tablist" aria-label="Slice dimension">
                {sliceKeys.map((k) => (
                  <button
                    key={k}
                    type="button"
                    role="tab"
                    aria-selected={sliceDim === k}
                    className={`tab-btn ${sliceDim === k ? 'active' : ''}`}
                    onClick={() => setSliceDim(k)}
                  >
                    {sliceDim === k && <span className="tab-active-pill" />}
                    <span>{k.replace(/_/g, ' ')}</span>
                  </button>
                ))}
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Slice</th>
                    <th className="num">Rows</th>
                    <th className="num">Positives</th>
                    <th className="num">Rate %</th>
                    <th className="num">PR-AUC</th>
                    <th className="num">Precision</th>
                    <th className="num">Recall</th>
                    <th className="num">F1</th>
                    <th className="num">TP / FP / FN</th>
                  </tr>
                </thead>
                <tbody>
                  {sliceRows.map((s) => (
                    <tr key={s.slice}>
                      <td style={{ fontWeight: 500 }}>{s.slice}</td>
                      <td className="num">{fmtCompact(s.rows)}</td>
                      <td className="num">{fmtInt(s.positives)}</td>
                      <td className="num">{(s.rate * 100).toFixed(4)}%</td>
                      <td className="num">{s.pr_auc === null ? '—' : fmtFixed(s.pr_auc, 4)}</td>
                      <td className="num">{(s.precision * 100).toFixed(1)}%</td>
                      <td className="num">{(s.recall * 100).toFixed(1)}%</td>
                      <td className="num">{fmtFixed(s.f1, 4)}</td>
                      <td className="num" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                        {fmtInt(s.tp)} / {fmtInt(s.fp)} / {fmtInt(s.fn)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {tab === 'six' && (
        <>
          <section className="surface-flush">
            <div className="surface-header">
              <div>
                <h2 className="section-title">Master 6-Dataset Stress-Test Table ({fmtInt(data.total_6_dataset_rows)} Total Rows)</h2>
                <p className="section-caption">Honest zero-shot transfer vs automated routed model vs in-domain upper bound</p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th className="num">Rows</th>
                    <th className="num">Pos %</th>
                    <th className="num">Match</th>
                    <th className="num">1-Tx Sdr</th>
                    <th className="num">
                      Overlap{' '}
                      <MetricHint
                        label="Sender/Receiver Overlap"
                        explanation="Percentage of sending accounts that also appear as receivers. 0% means one-way card-to-merchant flows."
                      />
                    </th>
                    <th className="num">
                      PSI{' '}
                      <MetricHint
                        label="Mean Feature PSI"
                        explanation="Measures drift vs HI-Medium without using labels. Above 1.5 indicates severe drift."
                      />
                    </th>
                    <th>4-Way Route</th>
                    <th className="num">Baseline ZS PR</th>
                    <th className="num">Routed ZS PR</th>
                    <th className="num">In-Domain PR</th>
                    <th>Key Caveat</th>
                  </tr>
                </thead>
                <tbody>
                  {data.six_dataset_table.map((d) => (
                    <tr key={d.dataset}>
                      <td style={{ fontWeight: 600 }}>{d.dataset}</td>
                      <td className="num">{fmtCompact(d.rows)}</td>
                      <td className="num">{d.prevalence_pct.toFixed(2)}%</td>
                      <td className="num">{d.schema_match_pct.toFixed(1)}%</td>
                      <td className="num">{d.single_tx_sender_pct !== null ? `${d.single_tx_sender_pct.toFixed(1)}%` : '—'}</td>
                      <td className="num">{d.sender_recv_overlap_pct !== null ? `${d.sender_recv_overlap_pct.toFixed(1)}%` : '—'}</td>
                      <td className="num">{d.mean_psi !== null ? d.mean_psi.toFixed(2) : '—'}</td>
                      <td><RouteTag route={d.routing?.route} /></td>
                      <td className="num">{fmtFixed(d.baseline_v1_pr_auc, 4)}</td>
                      <td className="num" style={{ fontWeight: 600, color: 'var(--accent)' }}>{fmtFixed(d.zero_shot_pr_auc, 4)}</td>
                      <td className="num">{fmtFixed(d.in_domain_pr_auc, 4)}</td>
                      <td className="wrap" style={{ fontSize: 12, color: 'var(--text-secondary)', maxWidth: 280 }}>{d.caveat}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="grid-2">
            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title">PR-AUC: Baseline vs Routed Zero-Shot vs In-Domain</h2>
                  <p className="section-caption">Shows why label-free routing beats blind HI-Medium transfer on bipartite/sparse data</p>
                </div>
              </div>
              <div className="chart-box tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={sixChartData} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" tick={{ fill: 'var(--chart-axis)', fontSize: 11.5 }} />
                    <YAxis domain={[0, 1]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} width={36} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11.5 }} />
                    <Bar dataKey="baseline" name="Baseline HI ZS" fill="var(--chart-4)" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="routed" name="Routed Zero-Shot" fill="var(--chart-1)" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="inDomain" name="In-Domain Trained" fill="var(--chart-2)" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="surface">
              <div className="section-header">
                <div>
                  <h2 className="section-title">SAML-D 17 Typologies: Recall @ Top 1%</h2>
                  <p className="section-caption">v1 (42f) vs Universal v2 (47f) vs De-shortcutted Invariant v2 (40f)</p>
                </div>
              </div>
              <div className="chart-box tall">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.saml_typologies.slice(0, 12)} layout="vertical" margin={{ top: 4, right: 14, left: 10, bottom: 0 }}>
                    <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                    <XAxis type="number" domain={[0, 100]} tick={{ fill: 'var(--chart-axis)', fontSize: 11 }} tickFormatter={(v) => `${v}%`} />
                    <YAxis type="category" dataKey="typology" width={158} tick={{ fill: 'var(--text-secondary)', fontSize: 11 }} />
                    <Tooltip formatter={(v: unknown) => `${Number(v).toFixed(1)}%`} />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="v1_recall_pct" name="v1 42f" fill="var(--chart-4)" radius={[0, 2, 2, 0]} />
                    <Bar dataKey="u47_recall_pct" name="v2 47f" fill="var(--chart-2)" radius={[0, 2, 2, 0]} />
                    <Bar dataKey="inv_recall_pct" name="Invariant 40f" fill="var(--chart-1)" radius={[0, 2, 2, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          <div className="callout">
            <AlertCircle size={16} aria-hidden="true" />
            <div>
              <strong>Why FinFraud5M scores near random (~0.037 vs 0.036 base):</strong> Every model (zero-shot, in-domain, and even the
              dataset&apos;s own precomputed fraud scores at PR=0.0442) confirms the labels are largely flat synthetic noise rather than a
              pipeline regression. Meanwhile naive multi-dataset pooling crashed HI-Medium from 0.571 to 0.0705 because SAML-D reverses
              simulator graph signs — which is why Meridian keeps anomaly and transfer lanes cleanly separated.
            </div>
          </div>
        </>
      )}
    </>
  )
}
