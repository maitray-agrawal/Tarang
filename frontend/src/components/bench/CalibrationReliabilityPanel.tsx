import type { ExperimentRow } from '../../api/types'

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

  return (
    <section className="tarang-card p-4 space-y-3 flex flex-col justify-between">
      <div>
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-sm font-bold text-[#0F1B22]">
            Calibration Reliability Diagram
          </h4>
          {proposed && (
            <span className="px-2 py-0.5 rounded bg-[#D7F2EA] text-[#0E7C7B] font-mono text-[10px] font-semibold">
              ECE {proposed.ece.mean.toFixed(3)} ± {proposed.ece.std.toFixed(3)}
            </span>
          )}
        </div>
        <p className="text-[11px] text-[#5B6B75]">
          Temperature-scaled calibration assessment vs y = x ideal diagonal
        </p>
      </div>

      {/* Honest placeholder: frozen v1 ExperimentResult omits reliability bin arrays */}
      <div className="rounded-xl border border-dashed border-[#7A8791]/60 bg-[#F8FAFC] p-3.5 space-y-2">
        <div className="text-[11px] font-mono font-semibold text-[#0F1B22]">
          Stored Artifact Summary (Scalar ECE / Brier)
        </div>
        {rows.length > 0 ? (
          <div className="space-y-1 text-[11px] font-mono">
            {rows.map((r) => (
              <div key={r.method} className="flex justify-between text-[#5B6B75]">
                <span>{r.method}</span>
                <span className="text-[#0F1B22]">
                  ECE {r.ece.mean.toFixed(2)} · Brier {r.brier.mean.toFixed(2)}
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
