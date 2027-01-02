import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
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
  ArrowRight,
  CheckCircle2,
  FileSpreadsheet,
  ShieldCheck,
} from 'lucide-react'
import { api, fmtCompact, fmtFixed, fmtInt, fmtUsd } from '../api'
import { RouteTag } from '../components/Badges'
import { MetricHint } from '../components/MetricHint'
import { RoiCalculator, type DepthMode } from '../components/ShowcaseSections'
import type { OverviewResponse } from '../types'

const SPLIT_META: Record<string, { window: string; role: string }> = {
  train: {
    window: 'Sep 1–11, 2022',
    role: 'Used to teach the models what historical laundering patterns look like.',
  },
  validation: {
    window: 'Sep 12–13, 2022',
    role: 'Used to pick the best cutoff threshold without touching final test results.',
  },
  test_normal: {
    window: 'Sep 14–16, 2022',
    role: 'Primary held-out benchmark reported in headline metrics (normal daily traffic).',
  },
  test_tail: {
    window: 'Sep 17–28, 2022',
    role: 'Collapsed-volume tail period (58.5% positive) — always separated honestly.',
  },
}

export function OverviewPage() {
  const [data, setData] = useState<OverviewResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dailyMetric, setDailyMetric] = useState<'tx_count' | 'positives'>('tx_count')
  const [calcDepth, setCalcDepth] = useState<DepthMode>('plain')

  useEffect(() => {
    let alive = true
    api
      .overview()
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

  if (error) {
    return (
      <div className="callout critical" role="alert">
        <AlertCircle size={16} aria-hidden="true" />
        <div>Failed to load operational overview: {error}</div>
      </div>
    )
  }

  if (!data) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
        <div className="skeleton" style={{ height: 64, width: '58%' }} />
        <div className="skeleton" style={{ height: 112 }} />
        <div className="skeleton" style={{ height: 320 }} />
      </div>
    )
  }

  const hiV2 = data.headline_models.hi_full_v2
  const hiV1 = data.headline_models.xgboost_v1
  const hiTail = data.headline_models.tail_period

  const totalRows = Number(data.summary.total_rows ?? 31898218)
  const totalPos = Number(data.summary.total_positives ?? data.summary.positives ?? 35230)
  const totalVol = Number(data.summary.total_volume_usd ?? 0)
  const rawRows = Number(data.audit.raw_rows ?? totalRows)
  const dupsRemoved = Number(data.audit.exact_duplicates_removed ?? 0)
  const invalidRows = Number(data.audit.invalid_rows ?? 0)
  const crossCurrRows = Number(data.summary.cross_currency ?? 0)
  const crossCurrPos = Number(data.summary.cross_currency_pos ?? 0)
  const uniqueAccts = Number(data.summary.unique_accounts ?? 0)

  const prAuc = Number(hiV2.pr_auc ?? hiV1.pr_auc ?? 0.6354)
  const lift = Number(hiV2.pr_auc_lift ?? hiV1.pr_auc_lift ?? 630.9)
  const p1000 = Number(hiV2.p_at_1000 ?? hiV1.precision_recall_at_k?.['1000']?.precision ?? 0.998)
  const f1 = Number(hiV2.f1 ?? hiV1.f1 ?? 0.6528)
  const tailPr = Number(hiTail.pr_auc ?? 0.9869)

  const formatChartData = data.formats.map((f) => ({
    name: f.pay_fmt,
    positives: f.positives,
    rate_pct: f.rate_pct,
  }))

  const activeWorkItems =
    (data.status_counts.reviewing ?? 0) +
    (data.status_counts.escalated ?? 0) +
    (data.status_counts.sar_filed ?? 0)

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Home &amp; Proof</h1>
          <p className="page-subtitle">
            Operational summary of the primary {data.dataset} evaluation ledger, data quality checks, 28-day traffic
            behavior, and automated model routing across {data.dataset_count} public benchmark datasets.
          </p>
        </div>
        <div className="header-actions">
          <Link to="/scorer" className="btn btn-primary">
            <FileSpreadsheet size={15} strokeWidth={1.5} aria-hidden="true" />
            Score a CSV
          </Link>
          <Link to="/alerts" className="btn">
            <AlertTriangle size={15} strokeWidth={1.5} aria-hidden="true" />
            Review Alerts
          </Link>
        </div>
      </div>

      {/* Headline Operational KPI Strip */}
      <section className="kpi-strip cols-5" aria-label="Operational overview metrics">
        <div className="kpi-cell">
          <span className="kpi-label">
            Clean HI-Medium rows
            <MetricHint
              label="Clean HI-Medium rows"
              explanation="Every valid transaction in the primary IBM AMLSim dataset was processed without sampling, after removing exact duplicate records."
            />
          </span>
          <span className="kpi-value">{fmtCompact(totalRows)}</span>
          <span className="kpi-note">
            {fmtInt(totalPos)} positive ({((totalPos / totalRows) * 100).toFixed(3)}%)
          </span>
        </div>

        <div className="kpi-cell">
          <span className="kpi-label">
            Total benchmarked
            <MetricHint
              label="Total benchmarked rows"
              explanation="Combined records tested across all six independent AML and fraud datasets to reveal both strengths and blind spots."
            />
          </span>
          <span className="kpi-value">{fmtCompact(data.total_6_dataset_rows)}</span>
          <span className="kpi-note">
            {data.dataset_count} datasets · {fmtUsd(totalVol)} HI vol
          </span>
        </div>

        <div className="kpi-cell">
          <span className="kpi-label">
            hi_full_v2 PR-AUC
            <MetricHint
              label="PR-AUC (Average Precision)"
              explanation="Headline ranking score when suspicious transfers are very rare (~0.1%). Random guessing scores 0.001 here; 0.6354 is about 631 times stronger."
            />
          </span>
          <span className="kpi-value accent">{fmtFixed(prAuc, 4)}</span>
          <span className="kpi-note">
            {lift.toFixed(1)}× lift · F1 {fmtFixed(f1, 4)}
          </span>
        </div>

        <div className="kpi-cell">
          <span className="kpi-label">
            Top 1,000 precision
            <MetricHint
              label="Precision at Top 1,000"
              explanation="If an investigation team checks only the 1,000 highest-scoring transfers, about 998 matched laundering labels in the held-out normal test."
            />
          </span>
          <span className="kpi-value positive">{(p1000 * 100).toFixed(1)}%</span>
          <span className="kpi-note">On normal Sep 14–16 test</span>
        </div>

        <div className="kpi-cell">
          <span className="kpi-label">
            Alert queue ready
            <MetricHint
              label="Alert queue ready"
              explanation="The 30,000 highest-risk held-out transfers stored with per-transaction explanation bars and local SQLite review status tracking."
            />
          </span>
          <span className="kpi-value">{fmtInt(data.alert_queue_size)}</span>
          <span className="kpi-note">
            {activeWorkItems > 0 ? `${fmtInt(activeWorkItems)} reviewed locally` : 'All ready for triage'}
          </span>
        </div>
      </section>

      {/* Data Quality Audit + Chronological Splits */}
      <section className="grid-asymmetric">
        <div className="surface-flush">
          <div className="surface-header">
            <div>
              <h2 className="section-title">Chronological Evaluation Splits</h2>
              <p className="section-caption">No random shuffling — models always predict future days they have never seen</p>
            </div>
            <span className="tag tag-neutral mono">Zero leakage</span>
          </div>
          <div className="table-wrap">
            <table className="data-table alerts-compact" style={{ fontSize: 12 }}>
              <thead>
                <tr>
                  <th>Split</th>
                  <th>Window</th>
                  <th className="num">Rows</th>
                  <th className="num">Positives</th>
                  <th className="num">Rate</th>
                  <th>Role</th>
                </tr>
              </thead>
              <tbody>
                {data.splits.map((s) => {
                  const key = s.split ?? s.name ?? 'split'
                  const meta = SPLIT_META[key] ?? { window: s.window ?? '—', role: 'Evaluation partition' }
                  const rows = Number(s.transactions ?? s.rows ?? 0)
                  const pos = Number(s.positives ?? 0)
                  const rate = Number(s.rate ?? s.prevalence ?? 0) * 100
                  const shortRole =
                    key === 'train'
                      ? 'Model training history'
                      : key === 'validation'
                        ? 'Cutoff threshold tuning'
                        : key === 'test_normal'
                          ? 'Primary held-out benchmark'
                          : key === 'test_tail'
                            ? 'Collapsed tail (separate)'
                            : meta.role
                  return (
                    <tr key={key}>
                      <td className="mono" style={{ fontWeight: key === 'test_normal' ? 600 : 400 }}>{key}</td>
                      <td className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>{meta.window.replace(', 2022', '')}</td>
                      <td className="num">{fmtInt(rows)}</td>
                      <td className="num">{fmtInt(pos)}</td>
                      <td className="num" style={{ color: key === 'test_tail' ? 'var(--warning)' : 'var(--text-primary)' }}>
                        {rate.toFixed(key === 'test_tail' ? 2 : 3)}%
                      </td>
                      <td style={{ fontSize: 12, color: 'var(--text-secondary)', whiteSpace: 'normal' }}>{shortRole}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="surface" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
            <h2 className="section-title">Data Quality Audit</h2>
            <span className="tag tag-positive" style={{ gap: 4 }}>
              <CheckCircle2 size={12} aria-hidden="true" /> Verified
            </span>
          </div>
          <p style={{ fontSize: 12.5, color: 'var(--text-secondary)', lineHeight: 1.55 }}>
            Single-pass DuckDB ingestion checks every timestamp, sender, receiver, amount, and label before training.
          </p>
          <div style={{ display: 'flex', flexDirection: 'column', borderTop: '1px solid var(--border)' }}>
            {[
              { k: 'Raw CSV records read', v: fmtInt(rawRows) },
              { k: 'Exact duplicates removed', v: fmtInt(dupsRemoved) },
              { k: 'Invalid / malformed rows', v: fmtInt(invalidRows) },
              { k: 'Unique accounts indexed', v: fmtInt(uniqueAccts) },
              { k: 'Cross-currency rows (0 pos)', v: `${fmtInt(crossCurrRows)} (${fmtInt(crossCurrPos)} pos)` },
            ].map((row) => (
              <div
                key={row.k}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '9px 0',
                  borderBottom: '1px solid var(--border)',
                  fontSize: 12.5,
                  gap: 12,
                }}
              >
                <span style={{ color: 'var(--text-secondary)' }}>{row.k}</span>
                <span className="mono" style={{ fontWeight: 500, color: 'var(--text-primary)' }}>{row.v}</span>
              </div>
            ))}
          </div>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Source: <span className="mono">artifacts/metrics/eda_overview.json</span>
          </div>
        </div>
      </section>

      {/* Daily Traffic & Channel Concentration */}
      <section className="grid-asymmetric">
        <div className="surface">
          <div className="section-header">
            <div>
              <h2 className="section-title">Daily Traffic &amp; Suspicious Activity</h2>
              <p className="section-caption">
                Full 28-day span (Sep 1–28, 2022). Volume drops sharply on Sep 17 (tail PR-AUC {fmtFixed(tailPr, 4)} reported separately).
              </p>
            </div>
            <div className="tab-bar" role="tablist" aria-label="Daily chart metric">
              <button
                type="button"
                role="tab"
                aria-selected={dailyMetric === 'tx_count'}
                className={`tab-btn ${dailyMetric === 'tx_count' ? 'active' : ''}`}
                onClick={() => setDailyMetric('tx_count')}
              >
                {dailyMetric === 'tx_count' && <span className="tab-active-pill" />}
                <span>Volume</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={dailyMetric === 'positives'}
                className={`tab-btn ${dailyMetric === 'positives' ? 'active' : ''}`}
                onClick={() => setDailyMetric('positives')}
              >
                {dailyMetric === 'positives' && <span className="tab-active-pill" />}
                <span>Positives</span>
              </button>
            </div>
          </div>
          <div className="chart-box tall">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.daily} margin={{ top: 12, right: 14, left: 4, bottom: 0 }}>
                <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="date"
                  tick={{ fill: 'var(--chart-axis)', fontSize: 11 }}
                  tickFormatter={(d: string) => d.slice(5)}
                  axisLine={{ stroke: 'var(--border)' }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: 'var(--chart-axis)', fontSize: 11 }}
                  tickFormatter={(v: number) => fmtCompact(v)}
                  axisLine={false}
                  tickLine={false}
                  width={54}
                />
                <Tooltip
                  formatter={(value: unknown) => [
                    fmtInt(Number(value)),
                    dailyMetric === 'tx_count' ? 'Transactions' : 'Labeled positives',
                  ]}
                />
                <ReferenceLine
                  x="2022-09-17"
                  stroke="var(--highlight)"
                  strokeDasharray="4 4"
                  label={{ value: 'Tail starts', position: 'insideTopRight', fill: 'var(--highlight-ink)', fontSize: 11 }}
                />
                <Area
                  type="monotone"
                  dataKey={dailyMetric}
                  stroke={dailyMetric === 'tx_count' ? 'var(--chart-1)' : 'var(--chart-2)'}
                  strokeWidth={2}
                  fill={dailyMetric === 'tx_count' ? 'var(--chart-1)' : 'var(--chart-2)'}
                  fillOpacity={0.14}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="surface">
          <div className="section-header">
            <div>
              <h2 className="section-title">Channel Concentration</h2>
              <p className="section-caption">ACH transfers hold 87.3% of all positive labels in HI-Medium</p>
            </div>
          </div>
          <div className="chart-box tall">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={formatChartData} layout="vertical" margin={{ top: 4, right: 18, left: 6, bottom: 0 }}>
                <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: 'var(--chart-axis)', fontSize: 11 }}
                  tickFormatter={(v: number) => fmtCompact(v)}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={84}
                  tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(v: unknown, _n: unknown, props: any) => [
                    `${fmtInt(Number(v))} (${Number(props?.payload?.rate_pct ?? 0).toFixed(3)}%)`,
                    'Labeled positives',
                  ]}
                />
                <Bar dataKey="positives" radius={[0, 4, 4, 0]}>
                  {formatChartData.map((entry) => (
                    <Cell
                      key={entry.name}
                      fill={entry.name === 'ACH' ? 'var(--chart-2)' : 'var(--chart-1)'}
                      fillOpacity={entry.name === 'ACH' ? 0.92 : 0.72}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Automated 6-Dataset Router Summary */}
      <section className="surface-flush">
        <div className="surface-header">
          <div>
            <h2 className="section-title">6-Dataset Automated Router Summary</h2>
            <p className="section-caption">
              Before scoring any file, Meridian measures drift (PSI) and account overlap to pick the safest model lane
            </p>
          </div>
          <Link to="/models" className="btn btn-sm">
            Full Model Lab <ArrowRight size={13} aria-hidden="true" />
          </Link>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th className="num">Rows</th>
                <th>Assigned route</th>
                <th>Primary model</th>
                <th className="num">
                  Mean PSI{' '}
                  <MetricHint
                    label="PSI (Population Stability Index)"
                    explanation="How far a dataset differs from HI-Medium without using labels. Under 0.5 means close match; above 1.5 indicates major drift."
                  />
                </th>
                <th className="num">
                  Overlap %{' '}
                  <MetricHint
                    label="Sender/Receiver Overlap"
                    explanation="Share of senders that also receive funds. High overlap means looping bank networks; 0% means one-way card-to-merchant data."
                  />
                </th>
                <th className="num">Routed ZS PR</th>
                <th className="num">In-Domain PR</th>
              </tr>
            </thead>
            <tbody>
              {data.router_summary.map((r) => (
                <tr key={r.dataset}>
                  <td style={{ fontWeight: 500 }}>{r.dataset}</td>
                  <td className="num">{fmtCompact(r.rows)}</td>
                  <td><RouteTag route={r.route} /></td>
                  <td className="mono" style={{ fontSize: 12 }}>{r.primary_model}</td>
                  <td className="num">{r.mean_psi !== null && r.mean_psi !== undefined ? r.mean_psi.toFixed(2) : '—'}</td>
                  <td className="num">
                    {r.sender_recv_overlap_pct !== null && r.sender_recv_overlap_pct !== undefined
                      ? `${r.sender_recv_overlap_pct.toFixed(1)}%`
                      : '—'}
                  </td>
                  <td className="num" style={{ color: 'var(--accent)', fontWeight: 500 }}>
                    {fmtFixed(r.zero_shot_pr_auc, 4)}
                  </td>
                  <td className="num">{fmtFixed(r.in_domain_pr_auc, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Hubs & Currencies */}
      <section className="grid-2">
        <div className="surface-flush">
          <div className="surface-header">
            <div>
              <h2 className="section-title">High-Volume Hubs (Bank 070 Context)</h2>
              <p className="section-caption">Why hub specialists hit a ceiling — massive volume with 0 ACH rows</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Account</th>
                  <th className="num">TX Count</th>
                  <th className="num">Positives</th>
                  <th className="num">Rate %</th>
                  <th className="num">ACH</th>
                </tr>
              </thead>
              <tbody>
                {data.hubs.slice(0, 8).map((h) => (
                  <tr key={h.account_key}>
                    <td className="mono" style={{ fontSize: 12 }}>{h.account_key}</td>
                    <td className="num">{fmtInt(h.tx_count)}</td>
                    <td className="num">{fmtInt(h.positives)}</td>
                    <td className="num">{h.rate_pct.toFixed(3)}%</td>
                    <td className="num">{fmtInt(h.ach_count)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="surface-flush">
          <div className="surface-header">
            <div>
              <h2 className="section-title">Leading Currencies (USD Normalized)</h2>
              <p className="section-caption">Converted during ingestion using fixed reference FX rates</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Currency</th>
                  <th className="num">TX Count</th>
                  <th className="num">Positives</th>
                  <th className="num">Rate %</th>
                  <th className="num">Volume (USD)</th>
                </tr>
              </thead>
              <tbody>
                {data.currencies.slice(0, 8).map((c) => (
                  <tr key={c.pay_curr}>
                    <td style={{ fontWeight: 500 }}>{c.pay_curr}</td>
                    <td className="num">{fmtCompact(c.tx_count)}</td>
                    <td className="num">{fmtInt(c.positives)}</td>
                    <td className="num">{c.rate_pct.toFixed(3)}%</td>
                    <td className="num">{fmtUsd(c.volume_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Interactive Alert-Noise Savings Calculator */}
      <section style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <div>
            <h2 className="section-title">Estimate First-Pass Workload Savings</h2>
            <p className="section-caption">Adjust score cutoff and analyst cost assumptions against the real rule baseline</p>
          </div>
          <div className="tab-bar" role="tablist" aria-label="Calculator explanation style">
            <button
              type="button"
              role="tab"
              aria-selected={calcDepth === 'plain'}
              className={`tab-btn ${calcDepth === 'plain' ? 'active' : ''}`}
              onClick={() => setCalcDepth('plain')}
            >
              {calcDepth === 'plain' && <span className="tab-active-pill" />}
              <span>Plain English</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={calcDepth === 'technical'}
              className={`tab-btn ${calcDepth === 'technical' ? 'active' : ''}`}
              onClick={() => setCalcDepth('technical')}
            >
              {calcDepth === 'technical' && <span className="tab-active-pill" />}
              <span>Technical</span>
            </button>
          </div>
        </div>
        <RoiCalculator depth={calcDepth} />
      </section>

      <div className="callout positive">
        <ShieldCheck size={17} aria-hidden="true" />
        <div>
          <strong>Transparency note:</strong> Every metric on this page comes from committed chronological evaluation
          artifacts (<span className="mono">summary.json</span>, <span className="mono">eda_overview.json</span>, and{' '}
          <span className="mono">v2_comparison_report.json</span>). Weak segments — such as HI-Medium&apos;s Sep 17–28
          collapsed tail, Bank 070 hub ceiling, and synthetic dataset drift — are reported directly alongside strong results.
        </div>
      </div>
    </>
  )
}
