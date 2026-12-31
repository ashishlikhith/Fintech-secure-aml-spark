import { useMemo, useState } from 'react'
import { fmtUsd } from '../api'
import type { GraphEdge, GraphNode } from '../types'

interface EgoGraphProps {
  nodes: GraphNode[]
  edges: GraphEdge[]
  focusTxId: number
  onSelectEdge?: (txId: number) => void
}

interface PositionedNode extends GraphNode {
  x: number
  y: number
}

export function EgoGraph({ nodes, edges, focusTxId, onSelectEdge }: EgoGraphProps) {
  const [hoveredNode, setHoveredNode] = useState<string | null>(null)
  const [hoveredEdge, setHoveredEdge] = useState<number | null>(null)

  const W = 760
  const H = 370

  const { posNodes, posMap } = useMemo(() => {
    const sender = nodes.find((n) => n.role === 'sender')
    const receiver = nodes.find((n) => n.role === 'receiver')
    const others = nodes.filter((n) => n.role !== 'sender' && n.role !== 'receiver')

    const placed: PositionedNode[] = []
    if (sender && receiver && sender.id === receiver.id) {
      placed.push({ ...sender, x: W / 2, y: H / 2 })
    } else {
      if (sender) placed.push({ ...sender, x: W * 0.36, y: H * 0.5 })
      if (receiver) placed.push({ ...receiver, x: W * 0.64, y: H * 0.5 })
    }

    // Partition neighbors left (attached primarily to sender) vs right (attached to receiver).
    const sId = sender?.id
    const rId = receiver?.id
    const leftPeers: GraphNode[] = []
    const rightPeers: GraphNode[] = []
    others.forEach((n, idx) => {
      const touchesSender = edges.some((e) => (e.source === n.id && e.target === sId) || (e.target === n.id && e.source === sId))
      const touchesRecv = edges.some((e) => (e.source === n.id && e.target === rId) || (e.target === n.id && e.source === rId))
      if (touchesSender && !touchesRecv) leftPeers.push(n)
      else if (touchesRecv && !touchesSender) rightPeers.push(n)
      else (idx % 2 === 0 ? leftPeers : rightPeers).push(n)
    })

    const placeArc = (list: GraphNode[], cx: number, cy: number, radiusX: number, radiusY: number, startAngle: number, endAngle: number) => {
      if (list.length === 0) return
      list.forEach((n, i) => {
        const t = list.length === 1 ? 0.5 : i / (list.length - 1)
        const angle = startAngle + (endAngle - startAngle) * t
        const hopBoost = n.role === 'hop2' ? 1.18 : 1.0
        placed.push({
          ...n,
          x: Math.max(46, Math.min(W - 46, cx + Math.cos(angle) * radiusX * hopBoost)),
          y: Math.max(42, Math.min(H - 42, cy + Math.sin(angle) * radiusY * hopBoost)),
        })
      })
    }

    placeArc(leftPeers, W * 0.34, H * 0.5, 225, 138, Math.PI * 0.62, Math.PI * 1.38)
    placeArc(rightPeers, W * 0.66, H * 0.5, 225, 138, -Math.PI * 0.38, Math.PI * 0.38)

    const map = new Map<string, PositionedNode>()
    placed.forEach((p) => map.set(p.id, p))
    return { posNodes: placed, posMap: map }
  }, [nodes, edges])

  const activeEdge = edges.find((e) => e.tx_id === hoveredEdge)
  const activeNode = hoveredNode ? posMap.get(hoveredNode) : null

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div
        style={{
          width: '100%',
          overflowX: 'auto',
          border: '1px solid var(--border)',
          borderRadius: 'var(--r-md)',
          background: 'var(--bg-canvas)',
        }}
      >
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', minWidth: 520, height: 340, display: 'block' }} role="img" aria-label="Transaction ego network graph">
          <defs>
            <marker id="arrow-muted" markerWidth="6" markerHeight="6" refX="14" refY="3" orient="auto">
              <path d="M0,0 L6,3 L0,6 Z" fill="var(--chart-axis)" opacity="0.55" />
            </marker>
            <marker id="arrow-focus" markerWidth="7" markerHeight="7" refX="16" refY="3.5" orient="auto">
              <path d="M0,0 L7,3.5 L0,7 Z" fill="var(--accent)" />
            </marker>
            <marker id="arrow-pos" markerWidth="7" markerHeight="7" refX="15" refY="3.5" orient="auto">
              <path d="M0,0 L7,3.5 L0,7 Z" fill="var(--critical)" />
            </marker>
          </defs>

          {/* Directed Edges */}
          {edges.map((e, idx) => {
            const s = posMap.get(e.source)
            const t = posMap.get(e.target)
            if (!s || !t) return null
            const isSelf = s.id === t.id
            const isFocus = e.tx_id === focusTxId || e.is_focus
            const isConnected = hoveredNode && (e.source === hoveredNode || e.target === hoveredNode)
            const isHov = hoveredEdge === e.tx_id
            const dim = (hoveredNode && !isConnected) || (hoveredEdge !== null && !isHov)
            const strokeColor = e.label === 1 ? 'var(--critical)' : isFocus ? 'var(--accent)' : 'var(--chart-axis)'
            const opacity = dim ? 0.14 : isFocus || isHov ? 0.95 : e.label === 1 ? 0.72 : 0.32
            const sw = isFocus || isHov ? 2.6 : e.label === 1 ? 1.8 : 1.15
            const marker = e.label === 1 ? 'url(#arrow-pos)' : isFocus ? 'url(#arrow-focus)' : 'url(#arrow-muted)'

            if (isSelf) {
              return (
                <path
                  key={`${e.tx_id}-${idx}`}
                  d={`M ${s.x - 10} ${s.y - 14} C ${s.x - 42} ${s.y - 68}, ${s.x + 42} ${s.y - 68}, ${s.x + 10} ${s.y - 14}`}
                  fill="none"
                  stroke={strokeColor}
                  strokeWidth={sw}
                  opacity={opacity}
                  onMouseEnter={() => setHoveredEdge(e.tx_id)}
                  onMouseLeave={() => setHoveredEdge(null)}
                  onClick={() => onSelectEdge?.(e.tx_id)}
                  style={{ cursor: 'pointer' }}
                />
              )
            }

            const mx = (s.x + t.x) / 2
            const my = (s.y + t.y) / 2
            const dx = t.x - s.x
            const dy = t.y - s.y
            const curve = ((idx % 5) - 2) * 14 * (isFocus ? 0 : 1)
            const norm = Math.hypot(dx, dy) || 1
            const cx = mx - (dy / norm) * curve
            const cy = my + (dx / norm) * curve

            return (
              <path
                key={`${e.tx_id}-${idx}`}
                d={`M ${s.x} ${s.y} Q ${cx} ${cy} ${t.x} ${t.y}`}
                fill="none"
                stroke={strokeColor}
                strokeWidth={sw}
                opacity={opacity}
                strokeDasharray={e.hop === 2 ? '4 3' : undefined}
                markerEnd={marker}
                onMouseEnter={() => setHoveredEdge(e.tx_id)}
                onMouseLeave={() => setHoveredEdge(null)}
                onClick={() => onSelectEdge?.(e.tx_id)}
                style={{ cursor: 'pointer', transition: 'opacity 140ms var(--ease-out)' }}
              />
            )
          })}

          {/* Nodes */}
          {posNodes.map((n) => {
            const isFocal = n.role === 'sender' || n.role === 'receiver'
            const r = isFocal ? 16 : n.role === 'hop1' ? 9 : 7
            const fill =
              n.role === 'sender'
                ? 'var(--accent)'
                : n.role === 'receiver'
                  ? 'var(--highlight)'
                  : n.has_positive
                    ? 'var(--critical)'
                    : 'var(--bg-card)'
            const stroke = isFocal ? 'var(--bg-card)' : n.has_positive ? 'var(--critical)' : 'var(--border-strong)'
            const isHov = hoveredNode === n.id

            return (
              <g
                key={n.id}
                transform={`translate(${n.x}, ${n.y})`}
                onMouseEnter={() => setHoveredNode(n.id)}
                onMouseLeave={() => setHoveredNode(null)}
                style={{ cursor: 'pointer' }}
              >
                <circle r={isHov ? r + 2.5 : r} fill={fill} stroke={stroke} strokeWidth={isFocal ? 2.5 : 1.5} />
                {isFocal && (
                  <>
                    <rect
                      x={-28}
                      y={-r - 23}
                      width={56}
                      height={16}
                      rx={4}
                      fill="var(--bg-canvas)"
                      fillOpacity={0.92}
                    />
                    <text
                      y={-r - 11}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="600"
                      fill="var(--text-primary)"
                    >
                      {n.role === 'sender' ? 'Sender' : 'Receiver'}
                    </text>
                    <rect
                      x={-Math.max(48, n.id.length * 3.6 + 10)}
                      y={r + 4}
                      width={Math.max(96, n.id.length * 7.2 + 20)}
                      height={18}
                      rx={4}
                      fill="var(--bg-canvas)"
                      fillOpacity={0.94}
                      stroke="var(--border)"
                      strokeWidth={0.75}
                    />
                    <text
                      y={r + 16.5}
                      textAnchor="middle"
                      fontSize="10.5"
                      fontFamily="var(--font-mono)"
                      fill="var(--text-secondary)"
                    >
                      {n.id}
                    </text>
                  </>
                )}
              </g>
            )
          })}
        </svg>
      </div>

      {/* Interactive Status Bar + Legend */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap', fontSize: 12 }}>
        <div style={{ display: 'flex', gap: 14, flexWrap: 'wrap', color: 'var(--text-muted)' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 9, height: 9, borderRadius: '50%', background: 'var(--accent)', display: 'inline-block' }} />
            Sender
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 9, height: 9, borderRadius: '50%', background: 'var(--highlight)', display: 'inline-block' }} />
            Receiver
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 9, height: 9, borderRadius: '50%', background: 'var(--critical)', display: 'inline-block' }} />
            Linked positive transfer
          </span>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span style={{ width: 14, height: 2, borderTop: '2px dashed var(--chart-axis)', display: 'inline-block' }} />
            2-hop peer link
          </span>
        </div>

        <div className="mono" style={{ color: 'var(--text-secondary)', fontSize: 11.5 }}>
          {activeEdge
            ? `TX #${activeEdge.tx_id} · ${activeEdge.pay_fmt} · ${fmtUsd(activeEdge.amt_usd)} · ${activeEdge.label === 1 ? 'Labeled Positive' : 'Normal'}`
            : activeNode
              ? `${activeNode.id} · ${activeNode.tx_count} local tx · ${fmtUsd(activeNode.total_usd)}`
              : `${nodes.length} accounts · ${edges.length} edges (click an arc to inspect)`}
        </div>
      </div>
    </div>
  )
}
