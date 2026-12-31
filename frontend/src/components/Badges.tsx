import type { DispositionStatus } from '../types'

export function RiskTag({ band }: { band: string }) {
  const b = (band || 'low').toLowerCase()
  const cls =
    b === 'critical'
      ? 'tag-critical'
      : b === 'high'
        ? 'tag-highlight'
        : b === 'medium'
          ? 'tag-warning'
          : 'tag-neutral'
  const label = b.charAt(0).toUpperCase() + b.slice(1)
  return <span className={`tag ${cls}`}>{label}</span>
}

const DISPOSITION_META: Record<DispositionStatus, { label: string; cls: string }> = {
  new: { label: 'New', cls: 'tag-neutral' },
  reviewing: { label: 'Reviewing', cls: 'tag-accent' },
  escalated: { label: 'Escalated', cls: 'tag-warning' },
  sar_filed: { label: 'SAR Filed', cls: 'tag-critical' },
  cleared: { label: 'Cleared', cls: 'tag-positive' },
}

export function DispositionTag({ status }: { status: DispositionStatus }) {
  const meta = DISPOSITION_META[status] ?? DISPOSITION_META.new
  return <span className={`tag ${meta.cls}`}>{meta.label}</span>
}

export function RouteTag({ route }: { route?: string | null }) {
  const r = route || 'unknown'
  if (r === 'full_hi_with_specialists') {
    return <span className="tag tag-positive">Full HI + Specialists</span>
  }
  if (r === 'universal_invariant_transfer') {
    return <span className="tag tag-accent">Invariant 40f Transfer</span>
  }
  if (r === 'sparse_anomaly_fallback') {
    return <span className="tag tag-warning">Sparse Anomaly Fallback</span>
  }
  if (r === 'bipartite_or_high_drift_anomaly') {
    return <span className="tag tag-highlight">Bipartite / Drift Anomaly</span>
  }
  return <span className="tag tag-neutral">{r}</span>
}

export function formatDisposition(status: DispositionStatus): string {
  return DISPOSITION_META[status]?.label ?? status
}
