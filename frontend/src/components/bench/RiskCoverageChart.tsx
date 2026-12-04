import type { RiskCoverageCurve } from '../../api/types'

export interface RiskCoverageChartProps {
  curves: RiskCoverageCurve[]
}

const BASELINE_CURVE_COLORS = ['#64748B', '#1F6FEB', '#475569']

export function RiskCoverageChart({ curves }: RiskCoverageChartProps) {
  const w = 340
  const h = 200
  const padL = 38
  const padB = 28
  const plotW = w - padL - 14
  const plotH = h - padB - 14

  const maxRisk = Math.max(
    0.75,
    ...curves.flatMap((c) => c.points.map(([, r]) => r)),
  )
  const yCeiling = maxRisk > 0.75 ? 1.0 : 0.75
  const ticks = yCeiling === 1.0 ? [0, 0.5, 1.0] : [0, 0.25, 0.5, 0.75]

  const styledCurves = curves.map((curve, idx) => {
    const lower = curve.method.toLowerCase()
    const isProposed = lower.includes('proposed') || lower.includes('tarang')
    const isNull = lower.includes('null') || lower.includes('random')
    const color = isProposed
      ? '#0E7C7B'
      : isNull
        ? '#C2410C'
        : BASELINE_CURVE_COLORS[idx % BASELINE_CURVE_COLORS.length]
    const label = isNull
      ? `${curve.method} (Random Abstention)`
      : isProposed
        ? 'TARANG (Proposed)'
        : curve.method
    return { curve, isProposed, isNull, color, label }
  })

  return (
    <section className="tarang-card p-4 space-y-3">
      <div>
        <h4 className="text-sm font-bold text-[#0F1B22]">
          Risk-vs-Coverage vs Random Abstention
        </h4>
        <p className="text-[11px] text-[#5B6B75]">
          Selective risk across coverage against uniform random abstention from stored API curves
        </p>
      </div>

      {curves.length === 0 ? (
        <div className="h-44 rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] flex items-center justify-center text-xs font-mono text-[#5B6B75] px-4 text-center">
          No risk-coverage points stored for this experiment.
        </div>
      ) : (
        <div className="space-y-2">
          <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-2">
            <svg
              viewBox={`0 0 ${w} ${h}`}
              className="w-full h-44"
              aria-label="Risk vs Coverage Trade-off chart"
            >
              {ticks.map((riskTick) => {
                const y = 14 + (1 - riskTick / yCeiling) * plotH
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

              {styledCurves.map(({ curve, isProposed, isNull, color }) => {
                const path = curve.points
                  .map(([cov, risk], ptIdx) => {
                    const x = padL + Math.min(1, Math.max(0, cov)) * plotW
                    const y =
                      14 +
                      (1 - Math.min(yCeiling, Math.max(0, risk)) / yCeiling) * plotH
                    return `${ptIdx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
                  })
                  .join(' ')
                return (
                  <path
                    key={curve.method}
                    d={path}
                    fill="none"
                    stroke={color}
                    strokeWidth={isProposed ? 2.6 : isNull ? 2.0 : 1.5}
                    strokeDasharray={isProposed ? undefined : isNull ? '6 3' : '3 3'}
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

          <ul className="space-y-1 text-[10px] font-mono">
            {styledCurves.map(({ curve, color, label }) => {
              const lastPt = curve.points[curve.points.length - 1]
              return (
                <li key={curve.method} className="flex items-center justify-between gap-2 text-[#475569]">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="inline-block w-3 h-0.5"
                      style={{ backgroundColor: color }}
                    />
                    <span className="font-semibold text-[#0F1B22]">{label}</span>
                  </span>
                  {lastPt && (
                    <span>
                      @Cov {(lastPt[0] * 100).toFixed(0)}%: risk {lastPt[1].toFixed(3)}
                    </span>
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </section>
  )
}
