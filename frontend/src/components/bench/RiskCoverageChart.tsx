import type { RiskCoverageCurve } from '../../api/types'

export interface RiskCoverageChartProps {
  curves: RiskCoverageCurve[]
}

const CURVE_COLORS = ['#94A3B8', '#64748B', '#F5921E', '#1F6FEB', '#0E7C7B']

export function RiskCoverageChart({ curves }: RiskCoverageChartProps) {
  const w = 340
  const h = 200
  const padL = 38
  const padB = 28
  const plotW = w - padL - 14
  const plotH = h - padB - 14

  return (
    <section className="tarang-card p-4 space-y-3">
      <div>
        <h4 className="text-sm font-bold text-[#0F1B22]">
          Risk-vs-Coverage Trade-off
        </h4>
        <p className="text-[11px] text-[#5B6B75]">
          Selective risk across operating coverage from stored artifact curves
        </p>
      </div>

      {curves.length === 0 ? (
        <div className="h-44 rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] flex items-center justify-center text-xs font-mono text-[#5B6B75]">
          No risk-coverage points stored for this experiment.
        </div>
      ) : (
        <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-2">
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-44"
            aria-label="Risk vs Coverage Trade-off chart"
          >
            {[0, 0.25, 0.5].map((riskTick) => {
              const y = 14 + (1 - riskTick / 0.5) * plotH
              return (
                <g key={riskTick}>
                  <line
                    x1={padL}
                    x2={w - 14}
                    y1={y}
                    y2={y}
                    stroke="#E6E9EC"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={padL - 6}
                    y={y + 3}
                    textAnchor="end"
                    className="fill-[#5B6B75] text-[9px] font-mono"
                  >
                    {riskTick.toFixed(2)}
                  </text>
                </g>
              )
            })}

            {curves.map((curve, idx) => {
              const isProposed =
                curve.method.toLowerCase().includes('proposed') ||
                curve.method.toLowerCase().includes('tarang')
              const color = isProposed
                ? '#0E7C7B'
                : CURVE_COLORS[idx % CURVE_COLORS.length]
              const path = curve.points
                .map(([cov, risk], ptIdx) => {
                  const x = padL + Math.min(1, Math.max(0, cov)) * plotW
                  const y = 14 + (1 - Math.min(0.5, Math.max(0, risk)) / 0.5) * plotH
                  return `${ptIdx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
                })
                .join(' ')
              return (
                <path
                  key={curve.method}
                  d={path}
                  fill="none"
                  stroke={color}
                  strokeWidth={isProposed ? 2.5 : 1.5}
                  strokeDasharray={isProposed ? undefined : '4 3'}
                />
              )
            })}

            <text x={padL} y={h - 6} className="fill-[#5B6B75] text-[9px] font-mono">
              Cov 0.0
            </text>
            <text
              x={w - 14}
              y={h - 6}
              textAnchor="end"
              className="fill-[#5B6B75] text-[9px] font-mono"
            >
              Cov 1.0
            </text>
          </svg>
        </div>
      )}
    </section>
  )
}
