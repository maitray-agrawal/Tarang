import type { ExperimentRow } from '../../api/types'
import { TermTooltip } from '../TermTooltip'

export interface CalibrationReliabilityPanelProps {
  rows: ExperimentRow[]
}

export function CalibrationReliabilityPanel({
  rows,
}: CalibrationReliabilityPanelProps) {
  const proposed =
    rows.find(
      (r) =>
        r.method.toLowerCase().includes('proposed') ||
        r.method.toLowerCase().includes('tarang'),
    ) ?? rows[rows.length - 1]

  const w = 320
  const h = 135
  const padL = 110
  const padR = 46
  const barAreaW = w - padL - padR
  const displayRows = rows.slice(0, 6)
  const maxEce = Math.max(0.6, ...displayRows.map((r) => r.ece.mean))

  return (
    <section className="tarang-card p-4 space-y-3 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-sm font-bold text-[#0F1B22] flex items-center gap-1.5">
            <span>Calibration Diagram &amp; ECE Summary</span>
            <TermTooltip term="calibrationCaveat" ariaLabel="Near-Uniform Calibration Caveat tooltip" />
          </h4>
          {proposed && (
            <span className="px-2 py-0.5 rounded bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/40 font-mono text-[10px] font-semibold">
              ECE {proposed.ece.mean.toFixed(3)} ± {proposed.ece.std.toFixed(3)}
            </span>
          )}
        </div>
        <p className="text-[11px] text-[#5B6B75]">
          Expected Calibration Error &amp; Brier score from API rows (calibrated, near-uniform in this dataset; compare against UniformRandomNull &amp; StratifiedRandomNull).
        </p>
      </div>

      {displayRows.length > 0 && (
        <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-2.5">
          <svg
            viewBox={`0 0 ${w} ${h}`}
            className="w-full h-36"
            aria-label="Calibration Error comparison diagram"
          >
            <line
              x1={padL}
              x2={padL}
              y1={10}
              y2={h - 14}
              stroke="#0E7C7B"
              strokeWidth={1.5}
              strokeDasharray="3 2"
            />
            <text x={padL} y={h - 3} className="fill-[#0A5C5B] text-[8px] font-mono">
              Ideal ECE 0.00
            </text>
            {displayRows.map((r, i) => {
              const lower = r.method.toLowerCase()
              const isProposed = lower.includes('proposed') || lower.includes('tarang')
              const y = 12 + i * 18
              const bw = Math.max(2, (Math.min(maxEce, r.ece.mean) / maxEce) * barAreaW)
              return (
                <g key={r.method}>
                  <text
                    x={padL - 6}
                    y={y + 9}
                    textAnchor="end"
                    className={`text-[9px] font-mono ${
                      isProposed ? 'fill-[#0A5C5B] font-bold' : 'fill-[#475569]'
                    }`}
                  >
                    {r.method.length > 15 ? `${r.method.slice(0, 14)}…` : r.method}
                  </text>
                  <rect
                    x={padL}
                    y={y + 1}
                    width={bw}
                    height={10}
                    rx={2}
                    fill={isProposed ? '#0E7C7B' : lower.includes('null') ? '#C2410C' : '#64748B'}
                  />
                  <text
                    x={padL + bw + 4}
                    y={y + 9}
                    className="fill-[#0F1B22] text-[9px] font-mono"
                  >
                    {r.ece.mean.toFixed(3)}
                  </text>
                </g>
              )
            })}
          </svg>
        </div>
      )}

      <div className="rounded-xl border border-dashed border-[#7A8791]/60 bg-[#F8FAFC] p-3 space-y-1.5">
        {rows.length > 0 ? (
          <div className="space-y-1 text-[11px] font-mono">
            {rows.map((r) => (
              <div key={r.method} className="flex justify-between text-[#5B6B75]">
                <span>{r.method}</span>
                <span className="text-[#0F1B22]">
                  ECE {r.ece.mean.toFixed(3)} · Brier {r.brier.mean.toFixed(3)}
                </span>
              </div>
            ))}
          </div>
        ) : null}
        <p className="text-[10px] font-mono text-[#5B6B75] pt-1 border-t border-[#E6E9EC]">
          Binned reliability curve omitted until experiment artifacts expose per-bin accuracy tuples (never fabricated).
        </p>
      </div>
    </section>
  )
}
