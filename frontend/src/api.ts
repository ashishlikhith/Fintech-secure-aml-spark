import type {
  AlertsResponse,
  CaseNote,
  CsvValidation,
  DispositionStatus,
  InvestigateResponse,
  ModelsResponse,
  OverviewResponse,
  ScorerJob,
  SqlPreset,
  SqlRunResponse,
  ThresholdPreviewResponse,
} from './types'

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) msg = String(body.detail)
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  overview: () => req<OverviewResponse>('/api/overview'),
  alertFacets: () =>
    req<{
      splits: string[]
      formats: string[]
      currencies: string[]
      risk_bands: string[]
      dispositions: DispositionStatus[]
    }>('/api/alerts/facets'),
  alerts: (params: Record<string, string | number | undefined>) => {
    const q = new URLSearchParams()
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') q.set(k, String(v))
    })
    return req<AlertsResponse>(`/api/alerts?${q.toString()}`)
  },
  thresholdPreview: (rawThreshold: number) =>
    req<ThresholdPreviewResponse>(`/api/alerts/threshold-preview?raw_threshold=${rawThreshold}`),
  searchCases: (q: string) =>
    req<{
      results: Array<{
        tx_id: number
        ts: string
        sender_key: string
        receiver_key: string
        pay_fmt: string
        amt_usd: number
        raw_score: number
        risk_band: string
        label: number
      }>
    }>(`/api/investigate/search?q=${encodeURIComponent(q)}`),
  investigate: (txId: number) => req<InvestigateResponse>(`/api/investigate/${txId}`),
  setDisposition: (txId: number, status: DispositionStatus) =>
    req<{ tx_id: number; status: DispositionStatus; updated_at: string }>(`/api/cases/${txId}/disposition`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status }),
    }),
  addNote: (txId: number, body: string, author = 'Lead Analyst') =>
    req<CaseNote>(`/api/cases/${txId}/notes`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ body, author }),
    }),
  models: () => req<ModelsResponse>('/api/models'),
  sqlPresets: () => req<{ presets: SqlPreset[] }>('/api/sql/presets'),
  runSql: (query: string, limit = 250) =>
    req<SqlRunResponse>('/api/sql', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, limit }),
    }),
  uploadCsv: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return req<{
      job_id: string
      filename: string
      file_size_bytes: number
      headers: string[]
      sample_rows: string[][]
      suggested_map: Record<string, string>
      validation: CsvValidation
    }>('/api/scorer/upload', { method: 'POST', body: form })
  },
  startScorerJob: (job_id: string, col_map: Record<string, string>, top_pct: number) =>
    req<ScorerJob>('/api/scorer/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_id, col_map, top_pct }),
    }),
  listScorerJobs: () => req<{ jobs: ScorerJob[] }>('/api/scorer/jobs'),
  getScorerJob: (jobId: string) => req<ScorerJob>(`/api/scorer/jobs/${jobId}`),
  getJobAlerts: (jobId: string, lane: 'primary' | 'anomaly' = 'primary', limit = 100) =>
    req<{ columns: string[]; rows: Array<Array<string | number | null>>; lane: string }>(
      `/api/scorer/jobs/${jobId}/alerts?lane=${lane}&limit=${limit}`,
    ),
}

export function fmtCompact(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  if (Math.abs(n) >= 1e9) return `${(n / 1e9).toFixed(2)}B`
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(2)}M`
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}k`
  return n.toLocaleString()
}

export function fmtUsd(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  if (Math.abs(n) >= 1e12) return `$${(n / 1e12).toFixed(2)}T`
  if (Math.abs(n) >= 1e9) return `$${(n / 1e9).toFixed(2)}B`
  if (Math.abs(n) >= 1e6) return `$${(n / 1e6).toFixed(2)}M`
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: Math.abs(n) >= 1000 ? 0 : 2,
  }).format(n)
}

export function fmtInt(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return Math.round(n).toLocaleString('en-US')
}

export function fmtFixed(n: number | null | undefined, digits = 4): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  return n.toFixed(digits)
}
