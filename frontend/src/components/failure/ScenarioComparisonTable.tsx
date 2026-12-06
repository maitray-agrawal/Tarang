import { Link } from 'react-router-dom'
import type { WhatIfResponse } from '../../api/client'

export interface ScenarioComparisonTableProps {
  result: WhatIfResponse | null
  error: string | null
  loading: boolean
  isOfflineSynthetic: boolean
}

export function ScenarioComparisonTable({
  result,
  error,
  loading,
  isOfflineSynthetic,
}: ScenarioComparisonTableProps) {
  return (
    <section className="tarang-card p-5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold text-[#0F1B22]">
            Baseline Comparison Reference (Research Bench E1–E7)
          </h2>
          <p className="text-xs text-[#5B6B75]">
            Multi-seed E1–E7 baseline vs TARANG evaluation tables are served from{' '}
            <code className="font-mono">/api/experiments</code> without speculative client calls.
          </p>
        </div>
        {result?.synthetic_dev && (
          <span className="px-2 py-0.5 rounded bg-[#FFF7ED] text-[#B45309] font-mono text-[10px] font-semibold">
            synthetic_dev backend stub
          </span>
        )}
      </div>

      {loading ? (
        <div className="h-24 rounded-xl bg-[#F8FAFC] animate-pulse border border-[#E6E9EC]" />
      ) : error ? (
        <div className="rounded-xl border border-[#D64545]/35 bg-[#FEF2F2] p-4 text-xs font-mono text-[#991B1B]">
          {error}
        </div>
      ) : !result || result.rows.length === 0 ? (
        <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-4 flex flex-wrap items-center justify-between gap-3 text-xs font-mono text-[#5B6B75]">
          <span>
            {isOfflineSynthetic
              ? 'Offline demo active — use Research Bench for stored E1–E7 multi-seed baseline comparisons.'
              : 'Interactive per-window what-if baseline endpoint (/api/whatif/run) is intentionally disabled in v1 to avoid uncalibrated estimates; view stored E1–E7 baseline results in Research Bench.'}
          </span>
          <Link
            to="/bench"
            className="px-3 py-1.5 rounded-lg bg-[#0B2A33] text-white font-sans font-semibold text-xs hover:bg-[#081F26] shrink-0"
          >
            Open Research Bench →
          </Link>
        </div>
      ) : (
        <div
          tabIndex={0}
          role="region"
          aria-label="Scenario baseline comparison table"
          className="overflow-x-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7C7B]"
        >
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-[#E6E9EC] text-[11px] font-mono text-[#5B6B75]">
                <th className="py-2 pr-4 font-semibold">Method / Architecture</th>
                <th className="py-2 px-3 font-semibold text-right">Macro-F1 (↑)</th>
                <th className="py-2 px-3 font-semibold text-right">ECE (↓)</th>
                <th className="py-2 px-3 font-semibold text-right">Coverage</th>
                <th className="py-2 pl-3 font-semibold">Epistemic Guard Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E6E9EC] font-mono">
              {result.rows.map((row) => (
                <tr key={row.method} className="hover:bg-[#F8FAFC]">
                  <td className="py-2.5 pr-4 font-sans font-semibold text-[#0F1B22]">
                    {row.method}
                  </td>
                  <td className="py-2.5 px-3 text-right">{row.macro_f1.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right">{row.ece.toFixed(2)}</td>
                  <td className="py-2.5 px-3 text-right">{row.coverage.toFixed(2)}</td>
                  <td className="py-2.5 pl-3 text-[#5B6B75]">
                    {row.guard_action ?? '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
