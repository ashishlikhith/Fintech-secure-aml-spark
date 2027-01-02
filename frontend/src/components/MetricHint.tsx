import { useId, useState } from 'react'

interface MetricHintProps {
  label: string
  explanation: string
}

/** Accessible hover/focus/click plain-English explanation for technical AML metrics. */
export function MetricHint({ label, explanation }: MetricHintProps) {
  const [open, setOpen] = useState(false)
  const tipId = useId()

  return (
    <span
      className="metric-hint-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="metric-hint-btn"
        aria-label={`Explain ${label}`}
        aria-describedby={open ? tipId : undefined}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onClick={() => setOpen((v) => !v)}
      >
        ?
      </button>
      {open && (
        <span id={tipId} role="tooltip" className="metric-hint-pop">
          <strong style={{ display: 'block', marginBottom: 2, fontWeight: 500 }}>{label}</strong>
          {explanation}
        </span>
      )}
    </span>
  )
}
