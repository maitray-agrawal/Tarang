import type { ReconstructionReveal } from '../../api/types'
import { MODALITY_META } from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon } from '../Icons'

export interface RevealScoreboardCardProps {
  reveals: ReconstructionReveal[]
}

export function RevealScoreboardCard({ reveals }: RevealScoreboardCardProps) {
  const latest = reveals[0] ?? null
  const insideCount = reveals.filter((r) => r.primary_inside_band).length
  const meanNrmse =
    reveals.length > 0
      ? reveals.reduce((acc, r) => acc + r.nrmse, 0) / reveals.length
      : 0

  return (
    <section
      aria-label="Reconstruction Reveal on Reconnect Scoreboard"
      data-testid="reveal-scoreboard-card"
      className="tarang-card p-4 bg-white space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-[#0F1B22]">
            Reconstruction Reveal &amp; Session Scoreboard
          </h3>
          <p className="text-xs text-[#475569]">
            Compares Ghost Channel v2 temporary estimate against observed sensor features upon recovery.
          </p>
        </div>
        {reveals.length > 0 ? (
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
            <span className="px-2 py-0.5 rounded-full bg-[#F0FDFA] text-[#0A5C5B] border border-[#0E7C7B]/30 font-semibold">
              Reveals: {reveals.length}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-[#D7F2EA] text-[#0A5C5B] border border-[#0E7C7B]/30 font-semibold">
              In 90% Band: {insideCount}/{reveals.length}
            </span>
            <span className="px-2 py-0.5 rounded-full bg-[#F8FAFC] text-[#0F1B22] border border-[#E6E9EC] font-semibold">
              Mean nRMSE: {meanNrmse.toFixed(3)}
            </span>
          </div>
        ) : (
          <span className="px-2 py-0.5 rounded-full bg-[#F1F5F9] text-[#475569] font-mono text-[10px] font-semibold">
            Awaiting Reconnect Reveal
          </span>
        )}
      </div>

      {latest ? (
        <div className="space-y-3">
          <div
            data-testid="latest-reveal-summary"
            className={`rounded-xl border p-3.5 text-xs space-y-1.5 ${
              latest.primary_inside_band
                ? 'border-[#0E7C7B]/35 bg-[#F0FDFA]/70'
                : 'border-[#F5921E]/45 bg-[#FFF7ED]'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
              <span className="font-bold text-[#0F1B22]">
                {MODALITY_META[latest.modality].shortLabel} ({latest.primary_feature} · gap{' '}
                {latest.gap_length})
              </span>
              <span
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-semibold ${
                  latest.primary_inside_band
                    ? 'bg-[#D7F2EA] text-[#0A5C5B]'
                    : 'bg-[#FEF2F2] text-[#991B1B]'
                }`}
              >
                {latest.primary_inside_band ? (
                  <CheckCircleIcon className="w-3 h-3" />
                ) : (
                  <DiamondIcon className="w-3 h-3" />
                )}
                <span>
                  Inside 90% band: {latest.primary_inside_band ? 'Yes' : 'No'}
                </span>
              </span>
            </div>
            <p className="text-xs text-[#0F1B22] font-mono tabular-nums">
              We estimated{' '}
              <strong>{latest.estimated_value.toFixed(4)}</strong> (90% band [
              {latest.interval_low.toFixed(4)}, {latest.interval_high.toFixed(4)}]), the
              sensor says <strong>{latest.observed_value.toFixed(4)}</strong>, error{' '}
              <strong>{latest.primary_abs_error.toFixed(4)}</strong> (nRMSE{' '}
              {latest.nrmse.toFixed(3)}, feature hit rate{' '}
              {(latest.interval_hit_rate * 100).toFixed(0)}%).
            </p>
          </div>

          {reveals.length > 1 && (
            <div
              tabIndex={0}
              role="region"
              aria-label="Session reveal scoreboard table"
              className="overflow-x-auto rounded-lg border border-[#E6E9EC] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7C7B]"
            >
              <table className="w-full text-left border-collapse text-[11px] font-mono">
                <thead className="bg-[#F8FAFC] border-b border-[#E6E9EC] text-[#475569]">
                  <tr>
                    <th className="px-2.5 py-1.5 font-semibold">Modality</th>
                    <th className="px-2.5 py-1.5 font-semibold">Estimated</th>
                    <th className="px-2.5 py-1.5 font-semibold">Observed</th>
                    <th className="px-2.5 py-1.5 font-semibold">Error / nRMSE</th>
                    <th className="px-2.5 py-1.5 font-semibold">Inside Band</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E6E9EC] bg-white">
                  {reveals.slice(0, 6).map((rev) => (
                    <tr key={`${rev.window_id}-${rev.modality}-${rev.observed_at}`}>
                      <td className="px-2.5 py-1.5 font-semibold text-[#0F1B22]">
                        {MODALITY_META[rev.modality].shortLabel} (g={rev.gap_length})
                      </td>
                      <td className="px-2.5 py-1.5 tabular-nums">
                        {rev.estimated_value.toFixed(4)}
                      </td>
                      <td className="px-2.5 py-1.5 tabular-nums">
                        {rev.observed_value.toFixed(4)}
                      </td>
                      <td className="px-2.5 py-1.5 tabular-nums">
                        {rev.primary_abs_error.toFixed(4)} ({rev.nrmse.toFixed(3)})
                      </td>
                      <td className="px-2.5 py-1.5 font-semibold">
                        {rev.primary_inside_band ? 'Yes' : 'No'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-[#CBD5E1] bg-[#F8FAFC] p-3 text-xs text-[#475569]">
          Trigger a fault (Step 2) and click <strong>Reconnect &amp; Recover</strong> (Step 4) to reveal estimated vs newly observed sensor features and 90% band hit/miss.
        </div>
      )}
    </section>
  )
}
