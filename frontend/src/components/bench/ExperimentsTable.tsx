import type { ExperimentRow, MetricSummary } from '../../api/types'
import { InfoIcon } from '../Icons'

export interface ExperimentsTableProps {
  rows: ExperimentRow[]
  seeds?: number
}

function formatSummaryWithCi(m: MetricSummary, seeds: number): { main: string; ci: string | null } {
  const main = `${m.mean.toFixed(3)} ± ${m.std.toFixed(3)}`
  if (m.std <= 0 || seeds <= 1) {
    return { main, ci: null }
  }
  const half = (1.96 * m.std) / Math.sqrt(seeds)
  const lo = (m.mean - half).toFixed(3)
  const hi = (m.mean + half).toFixed(3)
  return { main, ci: `95% CI [${lo}, ${hi}]` }
}

function formatMethodLabel(method: string): {
  label: string
  category: 'proposed' | 'null' | 'baseline'
  tooltip?: string
} {
  const lower = method.toLowerCase()
  if (lower === 'proposed' || lower.includes('tarang')) {
    return {
      label: method === 'proposed' || method === 'TARANG' ? 'TARANG (Proposed)' : `${method} (TARANG)`,
      category: 'proposed',
      tooltip: 'Reliability-conditioned fusion + Signal DNA + abstention gate',
    }
  }
  if (lower.includes('null') || lower.includes('random') || lower.includes('majority')) {
    return {
      label: method,
      category: 'null',
      tooltip: 'Empirical random / majority chance baseline',
    }
  }
  return { label: method, category: 'baseline' }
}

export function ExperimentsTable({ rows, seeds = 5 }: ExperimentsTableProps) {
  return (
    <div className="tarang-card overflow-hidden">
      <div
        tabIndex={0}
        role="region"
        aria-label="Experiment comparison metrics table"
        className="w-full overflow-x-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7C7B]"
      >
        <table className="w-full min-w-[820px] table-fixed border-collapse text-left text-xs">
          <thead className="bg-[#F8FAFC] border-b border-[#E6E9EC] text-[11px] font-mono text-[#5B6B75]">
            <tr>
              <th className="w-[215px] py-3 pl-4 pr-2 font-semibold">Method</th>
              <th className="py-3 px-2 font-semibold text-right">Macro-F1 (↑)</th>
              <th className="py-3 px-2 font-semibold text-right">PR-AUC (↑)</th>
              <th className="py-3 px-2 font-semibold text-right">ECE (↓)</th>
              <th className="py-3 px-2 font-semibold text-right">Brier (↓)</th>
              <th className="py-3 px-2 font-semibold text-right">Coverage (↑)</th>
              <th className="py-3 px-2 font-semibold text-right">Selective Risk (↓)</th>
              <th className="py-3 pl-2 pr-4 font-semibold text-right">Retention (↑)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E6E9EC] font-mono tabular-nums">
            {rows.map((row) => {
              const meta = formatMethodLabel(row.method)
              const cells = [
                row.macro_f1,
                row.pr_auc,
                row.ece,
                row.brier,
                row.coverage,
                row.selective_risk,
                row.retention,
              ].map((m) => formatSummaryWithCi(m, seeds))

              return (
                <tr
                  key={row.method}
                  className={
                    meta.category === 'proposed'
                      ? 'bg-[#D7F2EA]/35 font-semibold text-[#0F1B22]'
                      : meta.category === 'null'
                        ? 'bg-[#FFF7ED]/45 text-[#475569]'
                        : 'hover:bg-[#F8FAFC] text-[#0F1B22]'
                  }
                >
                  <td className="py-2.5 pl-4 pr-2 font-sans text-xs">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span
                        className={
                          meta.category === 'proposed'
                            ? 'font-bold text-[#0A5C5B]'
                            : 'font-medium text-[#0F1B22]'
                        }
                      >
                        {meta.label}
                      </span>
                      {meta.category === 'null' && (
                        <span className="px-1.5 py-0.5 rounded bg-[#FFEDD5] text-[#9A3412] font-mono text-[9px] font-bold uppercase">
                          Random Null
                        </span>
                      )}
                      {meta.tooltip && (
                        <span
                          title={meta.tooltip}
                          className="text-[#0E7C7B] cursor-help"
                        >
                          <InfoIcon className="w-3.5 h-3.5" />
                        </span>
                      )}
                    </div>
                  </td>
                  {cells.map((cell, idx) => (
                    <td
                      key={idx}
                      className={`py-2.5 px-2 text-right whitespace-nowrap ${
                        idx === cells.length - 1 ? 'pr-4' : ''
                      }`}
                    >
                      <div>{cell.main}</div>
                      {cell.ci && (
                        <div className="text-[10px] text-[#5B6B75] font-normal">{cell.ci}</div>
                      )}
                    </td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
