import type { ExperimentRow } from '../../api/types'

export interface AblationBarChartProps {
  rows: ExperimentRow[]
}

export function AblationBarChart({ rows }: AblationBarChartProps) {
  return (
    <section className="tarang-card p-4 space-y-3">
      <div>
        <h4 className="text-sm font-bold text-[#0F1B22]">
          Ablation &amp; Baseline Macro-F1
        </h4>
        <p className="text-[11px] text-[#5B6B75]">
          Stored artifact comparison across baseline architectures and TARANG
        </p>
      </div>

      {rows.length === 0 ? (
        <div className="h-44 rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] flex items-center justify-center text-xs font-mono text-[#5B6B75]">
          No ablation rows available.
        </div>
      ) : (
        <div className="space-y-2.5 pt-1">
          {rows.map((row) => {
            const isProposed =
              row.method.toLowerCase().includes('proposed') ||
              row.method.toLowerCase().includes('tarang')
            const pct = Math.min(100, Math.max(0, row.macro_f1.mean * 100))
            return (
              <div key={row.method} className="space-y-1 text-xs font-mono">
                <div className="flex items-center justify-between">
                  <span className={isProposed ? 'font-bold text-[#0E7C7B]' : 'text-[#0F1B22]'}>
                    {isProposed ? 'TARANG (Proposed)' : row.method}
                  </span>
                  <span className="font-semibold text-[#0F1B22]">
                    {row.macro_f1.mean.toFixed(2)} ± {row.macro_f1.std.toFixed(2)}
                  </span>
                </div>
                <div className="h-2.5 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${pct}%`,
                      backgroundColor: isProposed ? '#0E7C7B' : '#64748B',
                    }}
                  />
                </div>
              </div>
            )
          })}
        </div>
      )}
    </section>
  )
}
