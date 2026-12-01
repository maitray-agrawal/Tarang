import type { ExperimentRow, MetricSummary } from '../../api/types'
import { InfoIcon } from '../Icons'

export interface ExperimentsTableProps {
  rows: ExperimentRow[]
}

function formatSummary(m: MetricSummary): string {
  return `${m.mean.toFixed(2)} ± ${m.std.toFixed(2)}`
}

function formatMethodLabel(method: string): {
  label: string
  isProposed: boolean
  tooltip?: string
} {
  const lower = method.toLowerCase()
  if (lower === 'proposed' || lower.includes('tarang')) {
    return {
      label: 'TARANG (Proposed)',
      isProposed: true,
      tooltip: 'Dynamic Bayesian Fusion + Ghost Channel + Selective Abstention',
    }
  }
  return { label: method, isProposed: false }
}

export function ExperimentsTable({ rows }: ExperimentsTableProps) {
  return (
    <div className="tarang-card overflow-hidden">
      <div className="w-full">
        <table className="w-full table-fixed border-collapse text-left text-xs">
          <thead className="bg-[#F8FAFC] border-b border-[#E6E9EC] text-[11px] font-mono text-[#5B6B75]">
            <tr>
              <th className="w-[180px] py-3 pl-4 pr-2 font-semibold">Method</th>
              <th className="py-3 px-2 font-semibold text-right">Macro-F1 (↑)</th>
              <th className="py-3 px-2 font-semibold text-right">PR-AUC (↑)</th>
              <th className="py-3 px-2 font-semibold text-right">ECE (↓)</th>
              <th className="py-3 px-2 font-semibold text-right">Brier (↓)</th>
              <th className="py-3 px-2 font-semibold text-right">Coverage (↑)</th>
              <th className="py-3 px-2 font-semibold text-right">Selective Risk (↓)</th>
              <th className="py-3 pl-2 pr-4 font-semibold text-right">Retention (↑)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E6E9EC] font-mono">
            {rows.map((row) => {
              const meta = formatMethodLabel(row.method)
              return (
                <tr
                  key={row.method}
                  className={
                    meta.isProposed
                      ? 'bg-[#D7F2EA]/35 font-semibold text-[#0F1B22]'
                      : 'hover:bg-[#F8FAFC] text-[#0F1B22]'
                  }
                >
                  <td className="py-3 pl-4 pr-2 font-sans text-xs">
                    <div className="inline-flex items-center gap-1.5 whitespace-nowrap">
                      <span className={meta.isProposed ? 'font-bold text-[#0E7C7B]' : 'font-medium'}>
                        {meta.label}
                      </span>
                      {meta.tooltip && (
                        <span
                          title={meta.tooltip}
                          aria-label={meta.tooltip}
                          className="text-[#0E7C7B] cursor-help"
                        >
                          <InfoIcon className="w-3.5 h-3.5" />
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="py-3 px-2 text-right whitespace-nowrap">
                    {formatSummary(row.macro_f1)}
                  </td>
                  <td className="py-3 px-2 text-right whitespace-nowrap">
                    {formatSummary(row.pr_auc)}
                  </td>
                  <td className="py-3 px-2 text-right whitespace-nowrap">
                    {formatSummary(row.ece)}
                  </td>
                  <td className="py-3 px-2 text-right whitespace-nowrap">
                    {formatSummary(row.brier)}
                  </td>
                  <td className="py-3 px-2 text-right whitespace-nowrap">
                    {formatSummary(row.coverage)}
                  </td>
                  <td className="py-3 px-2 text-right whitespace-nowrap">
                    {formatSummary(row.selective_risk)}
                  </td>
                  <td className="py-3 pl-2 pr-4 text-right whitespace-nowrap">
                    {formatSummary(row.retention)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
