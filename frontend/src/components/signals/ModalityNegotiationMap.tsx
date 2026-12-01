import type { StreamFrame } from '../../api/types'
import { isPhysicalModality, MODALITY_META } from '../../utils/modalityMeta'

export interface ModalityNegotiationMapProps {
  history: StreamFrame[]
}

export function ModalityNegotiationMap({ history }: ModalityNegotiationMapProps) {
  const frames = history.length > 0 ? history : []
  const w = 680
  const h = 210
  const padL = 36
  const padB = 26
  const plotW = w - padL - 12
  const plotH = h - padB - 12

  const buildArea = (key: 'vibration' | 'acoustic' | 'current') => {
    if (frames.length === 0) return ''
    const topPts: string[] = []
    const botPts: string[] = []

    frames.forEach((f, idx) => {
      const physical = f.modalities.filter((m) => isPhysicalModality(m.modality))
      const total = physical.reduce((s, m) => s + Math.max(0, m.weight), 0) || 1
      const vib = (physical.find((m) => m.modality === 'vibration')?.weight ?? 0) / total
      const ae = (physical.find((m) => m.modality === 'acoustic')?.weight ?? 0) / total
      const cur = (physical.find((m) => m.modality === 'current')?.weight ?? 0) / total

      let y0: number
      let y1: number
      if (key === 'vibration') {
        y0 = 0
        y1 = vib
      } else if (key === 'acoustic') {
        y0 = vib
        y1 = vib + ae
      } else {
        y0 = vib + ae
        y1 = Math.min(1, vib + ae + cur)
      }

      const x =
        frames.length === 1
          ? padL + plotW
          : padL + (idx / (frames.length - 1)) * plotW
      const pyTop = 12 + (1 - y1) * plotH
      const pyBot = 12 + (1 - y0) * plotH
      topPts.push(`${x.toFixed(1)},${pyTop.toFixed(1)}`)
      botPts.unshift(`${x.toFixed(1)},${pyBot.toFixed(1)}`)
    })

    return `M ${topPts.join(' L ')} L ${botPts.join(' L ')} Z`
  }

  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-[#0F1B22]">
            Modality Negotiation Map
          </h2>
          <p className="text-xs text-[#5B6B75]">
            Dynamic Bayesian weight evolution across replay frames (100% physical stack)
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
          {(['vibration', 'acoustic', 'current'] as const).map((mod) => (
            <span key={mod} className="inline-flex items-center gap-1.5 text-[#0F1B22]">
              <span
                className="w-2.5 h-2.5 rounded-sm"
                style={{ backgroundColor: MODALITY_META[mod].color }}
              />
              {MODALITY_META[mod].shortLabel}
            </span>
          ))}
        </div>
      </div>

      {frames.length === 0 ? (
        <div className="h-52 rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] flex items-center justify-center text-xs font-mono text-[#5B6B75]">
          No replay frame history accumulated yet.
        </div>
      ) : (
        <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-3">
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-52"
            aria-label="Modality Negotiation Map stacked weights chart"
          >
            {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
              const y = 12 + (1 - tick) * plotH
              return (
                <g key={tick}>
                  <line
                    x1={padL}
                    x2={w - 12}
                    y1={y}
                    y2={y}
                    stroke="#E6E9EC"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-[#5B6B75] text-[10px] font-mono"
                  >
                    {Math.round(tick * 100)}%
                  </text>
                </g>
              )
            })}

            <path d={buildArea('vibration')} fill="#0E7C7B" fillOpacity="0.82" />
            <path d={buildArea('acoustic')} fill="#F5921E" fillOpacity="0.82" />
            <path d={buildArea('current')} fill="#1F6FEB" fillOpacity="0.82" />

            {/* Failure markers */}
            {frames.map((f, idx) => {
              const hasEvent = f.modalities.some(
                (m) => isPhysicalModality(m.modality) && m.provenance === 'inferred',
              )
              if (!hasEvent) return null
              const x =
                frames.length === 1
                  ? padL + plotW
                  : padL + (idx / (frames.length - 1)) * plotW
              return (
                <line
                  key={f.seq}
                  x1={x}
                  x2={x}
                  y1={12}
                  y2={12 + plotH}
                  stroke="#D64545"
                  strokeWidth="1.5"
                  strokeDasharray="4 2"
                />
              )
            })}

            <text x={padL} y={h - 6} className="fill-[#5B6B75] text-[10px] font-mono">
              Seq {frames[0].seq}
            </text>
            <text
              x={w - 12}
              y={h - 6}
              textAnchor="end"
              className="fill-[#5B6B75] text-[10px] font-mono"
            >
              Seq {frames[frames.length - 1].seq} (Current Replay)
            </text>
          </svg>
        </div>
      )}
    </section>
  )
}
