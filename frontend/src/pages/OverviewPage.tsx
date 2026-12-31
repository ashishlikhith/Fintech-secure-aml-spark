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
import { AlertCircle, ArrowRight, FileSpreadsheet } from 'lucide-react'
import { api, fmtCompact, fmtFixed, fmtInt, fmtUsd } from '../api'
import { RouteTag } from '../components/Badges'
import type { OverviewResponse } from '../types'

export function OverviewPage() {
  const [data, setData] = useState<OverviewResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dailyMetric, setDailyMetric] = useState<'tx_count' | 'positives'>('tx_count')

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
      <div className="callout critical">
        <AlertCircle size={16} />
        <div>Failed to load overview metrics: {error}</div>
      </div>
    )
  }

  if (!data) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
        <div className="skeleton" style={{ height: 56, width: '48%' }} />
        <div className="skeleton" style={{ height: 108, width: '100%' }} />
        <div className="grid-asymmetric">
          <div className="skeleton" style={{ height: 340 }} />
          <div className="skeleton" style={{ height: 340 }} />
        </div>
      </div>
    )
  }

  const hiV2 = data.headline_models.hi_full_v2
  const hiV1 = data.headline_models.xgboost_v1
  const hiTail = data.headline_models.tail_period
  const totalTx = Number(data.summary.total_rows ?? 31898218)
  const totalPos = Number(data.summary.positives ?? 35230)
  const totalVol = Number(data.summary.total_volume_usd ?? 0)
  const openCount = (data.status_counts.reviewing ?? 0) + (data.status_counts.escalated ?? 0)

  const formatChartData = data.formats.map((f) => ({
    name: f.pay_fmt,
    positives: f.positives,
    rate_pct: f.rate_pct,
    tx_count: f.tx_count,
  }))

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Financial Crime Operations Ledger</h1>
          <p className="page-subtitle">
            Full-data anti-money-laundering analytics over {fmtInt(totalTx)} HI-Medium transactions — stress-tested across{' '}
            {data.dataset_count} datasets ({fmtInt(data.total_6_dataset_rows)} rows total) with zero sampling, zero Spark, and
            strictly causal feature engineering.
          </p>
        </div>
        <div className="header-actions">
          <Link to="/scorer" className="btn">
            <FileSpreadsheet size={15} strokeWidth={1.6} />
            Score CSV
          </Link>
          <Link to="/alerts" className="btn btn-primary">
            Triage Alert Queue
            <ArrowRight size={15} strokeWidth={1.6} />
          </Link>
        </div>
      </div>

      {/* Primary KPI Hairline Strip */}
      <section className="kpi-strip cols-5" aria-label="Headline system metrics">
        <div className="kpi-cell">
          <span className="kpi-label">HI-Medium rows</span>
          <span className="kpi-value">{fmtCompact(totalTx)}</span>
          <span className="kpi-note">{fmtInt(totalPos)} positives ({((totalPos / totalTx) * 100).toFixed(3)}%)</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">Stress-test coverage</span>
          <span className="kpi-value">{fmtCompact(data.total_6_dataset_rows)}</span>
          <span className="kpi-note">{data.dataset_count} datasets · {fmtUsd(totalVol)} HI vol</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">hi_full_v2 PR-AUC</span>
          <span className="kpi-value accent">{fmtFixed(hiV2.pr_auc ?? hiV1.pr_auc, 4)}</span>
          <span className="kpi-note">
            {hiV2.pr_auc_lift ? `${hiV2.pr_auc_lift}× lift` : '630.9× lift'} · test normal
          </span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">Precision @ Top 1,000</span>
          <span className="kpi-value positive">
            {(((hiV2.p_at_1000 ?? hiV1.precision_recall_at_k?.['1000']?.precision ?? 0.998) as number) * 100).toFixed(1)}%
          </span>
          <span className="kpi-note">F1 {fmtFixed(hiV2.f1 ?? hiV1.f1, 4)} · ROC {fmtFixed(hiV2.roc_auc ?? hiV1.roc_auc, 4)}</span>
        </div>
        <div className="kpi-cell">
          <span className="kpi-label">SHAP triage queue</span>
          <span className="kpi-value">{fmtInt(data.alert_queue_size)}</span>
          <span className="kpi-note">
            {openCount > 0 ? `${fmtInt(openCount)} in review` : `${fmtInt(data.status_counts.sar_filed)} SAR filed`} · SQLite backed
          </span>
        </div>
      </section>

      {/* Synthetic Tail Transparency Callout */}
      <div className="callout warning">
        <AlertCircle size={16} />
        <div>
          <strong>Temporal separation notice:</strong> On <span className="mono">2022-09-17</span>, HI-Medium daily volume drops
          below 1% of normal while the positive rate jumps to <span className="mono">58.45%</span> (4,084 of 6,987 tail rows).
          Headline metrics above evaluate strictly on <span className="mono">test_normal</span> (Sep 14–16, 6.88M rows); tail
          PR-AUC (<span className="mono">{fmtFixed(hiTail.pr_auc ?? 0.987, 4)}</span>) is always reported separately.
        </div>
      </div>

      {/* Main Chart Row (2/3 Volume + 1/3 Format Concentration) */}
      <section className="grid-asymmetric">
        <div className="surface">
          <div className="section-header">
            <div>
              <h2 className="section-title">Daily Traffic &amp; Laundering Activity</h2>
              <p className="section-caption">Full 28-day HI-Medium span (Sep 1–28, 2022) — dashed rule marks tail collapse</p>
            </div>
            <div className="tab-bar" role="tablist" aria-label="Daily chart metric">
              <button
                type="button"
                className={`tab-btn ${dailyMetric === 'tx_count' ? 'active' : ''}`}
                onClick={() => setDailyMetric('tx_count')}
              >
                {dailyMetric === 'tx_count' && <span className="tab-active-pill" />}
                <span>Volume</span>
              </button>
              <button
                type="button"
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
              <AreaChart data={data.daily} margin={{ top: 10, right: 12, left: 4, bottom: 0 }}>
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
                  formatter={(value: unknown) => [fmtInt(Number(value)), dailyMetric === 'tx_count' ? 'Transactions' : 'Positives']}
                  labelFormatter={(lbl) => `Date: ${lbl}`}
                />
                <ReferenceLine
                  x="2022-09-17"
                  stroke="var(--highlight)"
                  strokeDasharray="4 4"
                  label={{ value: 'Tail starts', position: 'insideTopRight', fill: 'var(--highlight)', fontSize: 11 }}
                />
                <Area
                  type="monotone"
                  dataKey={dailyMetric}
                  stroke={dailyMetric === 'tx_count' ? 'var(--chart-1)' : 'var(--chart-2)'}
                  strokeWidth={2}
                  fill={dailyMetric === 'tx_count' ? 'var(--chart-1)' : 'var(--chart-2)'}
                  fillOpacity={0.12}
                  activeDot={{ r: 4 }}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="surface">
          <div className="section-header">
            <div>
              <h2 className="section-title">Channel Concentration</h2>
              <p className="section-caption">ACH accounts for 87.3% of labeled positives</p>
            </div>
          </div>

          <div className="chart-box tall">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={formatChartData} layout="vertical" margin={{ top: 4, right: 18, left: 10, bottom: 0 }}>
                <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="3 3" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: 'var(--chart-axis)', fontSize: 11 }}
                  tickFormatter={(v: number) => fmtCompact(v)}
                  axisLine={{ stroke: 'var(--border)' }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                  width={84}
                />
                <Tooltip
                  formatter={(v: unknown, _name: unknown, props: any) => [
                    `${fmtInt(Number(v))} (${props.payload.rate_pct.toFixed(3)}%)`,
                    'Positives',
                  ]}
                />
                <Bar dataKey="positives" radius={[0, 4, 4, 0]}>
                  {formatChartData.map((entry) => (
                    <Cell key={entry.name} fill={entry.name === 'ACH' ? 'var(--chart-2)' : 'var(--chart-1)'} fillOpacity={entry.name === 'ACH' ? 0.92 : 0.72} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* 6-Dataset 4-Way Router Overview */}
      <section className="surface-flush">
        <div className="surface-header">
          <div>
            <h2 className="section-title">6-Dataset Automated Router Summary</h2>
            <p className="section-caption">
              Label-free routing across 55.2M rows using unseen schema rate, sender repeat rate, graph overlap, and PSI drift
            </p>
          </div>
          <Link to="/models" className="btn btn-sm">
            Open Benchmark Lab
            <ArrowRight size={13} />
          </Link>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th className="num">Rows</th>
                <th className="num">Overlap %</th>
                <th className="num">Mean PSI</th>
                <th>Assigned 4-Way Route</th>
                <th>Primary Model</th>
                <th className="num">Routed Zero-Shot PR</th>
                <th className="num">In-Domain PR</th>
              </tr>
            </thead>
            <tbody>
              {data.router_summary.map((r) => (
                <tr key={r.dataset}>
                  <td style={{ fontWeight: 500 }}>{r.dataset}</td>
                  <td className="num">{fmtInt(r.rows)}</td>
                  <td className="num">
                    {r.sender_recv_overlap_pct !== null && r.sender_recv_overlap_pct !== undefined
                      ? `${Number(r.sender_recv_overlap_pct).toFixed(1)}%`
                      : '—'}
                  </td>
                  <td className="num">
                    {r.mean_psi !== null && r.mean_psi !== undefined ? Number(r.mean_psi).toFixed(2) : '—'}
                  </td>
                  <td>
                    <RouteTag route={r.route} />
                  </td>
                  <td className="mono" style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                    {r.primary_model}
                  </td>
                  <td className="num">{fmtFixed(r.zero_shot_pr_auc, 4)}</td>
                  <td className="num">{fmtFixed(r.in_domain_pr_auc, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Bank 070 Hubs + Top Currencies */}
      <section className="grid-2">
        <div className="surface-flush">
          <div className="surface-header">
            <div>
              <h2 className="section-title">High-Volume Bank 070 Hubs</h2>
              <p className="section-caption">0 ACH transactions; positive rate stays near the 0.11% baseline</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Account</th>
                  <th className="num">Tx Count</th>
                  <th className="num">Positives</th>
                  <th className="num">Rate %</th>
                  <th className="num">ACH</th>
                </tr>
              </thead>
              <tbody>
                {data.hubs.slice(0, 8).map((h) => (
                  <tr key={h.account_key}>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {h.account_key}
                    </td>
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
              <h2 className="section-title">Leading Currencies (USD-Normalized)</h2>
              <p className="section-caption">Note: 485,137 cross-currency rows contain 0 labeled positives</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Currency</th>
                  <th className="num">Tx Count</th>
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
    </>
  )
}
