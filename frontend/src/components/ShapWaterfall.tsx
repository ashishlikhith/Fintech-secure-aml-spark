import type { ShapReason } from '../types'

interface ShapWaterfallProps {
  reasons: ShapReason[]
  compact?: boolean
}

export function ShapWaterfall({ reasons, compact = false }: ShapWaterfallProps) {
  if (!reasons || reasons.length === 0) {
    return (
      <div className="empty-state" style={{ padding: '20px 12px' }}>
        <span>No TreeSHAP explanation stored for this transaction.</span>
      </div>
    )
  }

  const maxAbs = Math.max(...reasons.map((r) => Math.abs(r.shap)), 0.01)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: compact ? 8 : 11 }}>
      {reasons.map((r) => {
        const isPos = r.shap >= 0
        const pct = Math.max(4, Math.min(100, (Math.abs(r.shap) / maxAbs) * 100))
        return (
          <div key={r.feature} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 12 }}>
              <span style={{ fontSize: 12.5, color: 'var(--text-primary)', fontWeight: 500, minWidth: 0 }}>
                {r.label || r.feature}
                <span style={{ color: 'var(--text-muted)', fontWeight: 400, marginLeft: 8 }} className="mono">
                  {typeof r.value === 'number' ? Number(r.value).toLocaleString(undefined, { maximumFractionDigits: 2 }) : String(r.value)}
                </span>
              </span>
              <span
                className="mono"
                style={{
                  fontSize: 12,
                  color: isPos ? 'var(--critical)' : 'var(--positive)',
                  flexShrink: 0,
                  fontWeight: 500,
                }}
              >
                {isPos ? '+' : ''}
                {r.shap.toFixed(3)}
              </span>
            </div>
            <div
              style={{
                height: compact ? 6 : 8,
                borderRadius: 3,
                background: 'var(--bg-raised)',
                position: 'relative',
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  width: `${pct}%`,
                  height: '100%',
                  borderRadius: 3,
                  background: isPos ? 'var(--critical)' : 'var(--positive)',
                  opacity: 0.88,
                  transition: 'width 260ms var(--ease-out)',
                }}
              />
            </div>
          </div>
        )
      })}
      <div style={{ display: 'flex', gap: 16, fontSize: 11.5, color: 'var(--text-muted)', paddingTop: 4 }}>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 10, height: 6, borderRadius: 2, background: 'var(--critical)', display: 'inline-block' }} />
          Raises risk score (log-odds)
        </span>
        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 10, height: 6, borderRadius: 2, background: 'var(--positive)', display: 'inline-block' }} />
          Lowers risk score
        </span>
      </div>
    </div>
  )
}
