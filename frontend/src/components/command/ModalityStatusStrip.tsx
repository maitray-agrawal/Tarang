import type { GhostStatus, ModalityStatus } from '../../api/types'
import { ALL_MODALITIES, MODALITY_META } from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon } from '../Icons'

export interface ModalityStatusStripProps {
  modalities: ModalityStatus[]
  ghost?: GhostStatus | null
}

type StripState = 'Observed' | 'Degraded' | 'Inferred' | 'Recovering' | 'Context'

function classifyStripState(
  status: ModalityStatus | undefined,
  modKey: string,
  ghost?: GhostStatus | null,
): StripState {
  if (modKey === 'mtconnect') return 'Context'
  if (!status) return 'Observed'
  if (status.recovery_phase === 'probation' || status.recovery_phase === 'restoring') {
    return 'Recovering'
  }
  if (status.provenance === 'inferred' || (ghost?.inferred && ghost.modality === modKey)) {
    return 'Inferred'
  }
  if (
    status.availability === 'degraded' ||
    status.availability === 'missing' ||
    status.recovery_phase === 'failed'
  ) {
    return 'Degraded'
  }
  return 'Observed'
}

const STATE_BADGE_STYLES: Record<StripState, string> = {
  Observed: 'bg-[#D7F2EA] text-[#0A5C5B] border-[#0E7C7B]/30',
  Degraded: 'bg-[#FEF2F2] text-[#991B1B] border-[#D64545]/35',
  Inferred: 'bg-[#FFF7ED] text-[#9A3412] border-[#F5921E]/45',
  Recovering: 'bg-[#F0FDFA] text-[#0A5C5B] border-[#0E7C7B]/45',
  Context: 'bg-[#F1F5F9] text-[#475569] border-[#E6E9EC]',
}

export function ModalityStatusStrip({ modalities, ghost }: ModalityStatusStripProps) {
  return (
    <section
      aria-label="Per-modality telemetry state strip"
      data-testid="modality-status-strip"
      className="tarang-card px-4 py-3 bg-white"
    >
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-2.5">
        {ALL_MODALITIES.map((modKey) => {
          const meta = MODALITY_META[modKey]
          const st = modalities.find((m) => m.modality === modKey)
          const stateLabel = classifyStripState(st, modKey, ghost)
          return (
            <div
              key={modKey}
              className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] px-3 py-2 flex items-center justify-between gap-2 min-w-0"
            >
              <div className="min-w-0">
                <div className="text-xs font-semibold text-[#0F1B22] truncate">
                  {meta.shortLabel}
                </div>
                <div className="text-[11px] font-mono text-[#475569] tabular-nums">
                  {meta.isPhysical && st
                    ? `H ${st.reliability.toFixed(2)} · W ${(st.weight * 100).toFixed(0)}%`
                    : 'Context Only · 0%'}
                </div>
              </div>
              <span
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border font-mono text-[10px] font-bold shrink-0 ${STATE_BADGE_STYLES[stateLabel]}`}
              >
                {stateLabel === 'Inferred' ? (
                  <DiamondIcon className="w-2.5 h-2.5" />
                ) : stateLabel === 'Observed' ? (
                  <CheckCircleIcon className="w-2.5 h-2.5" />
                ) : null}
                <span>{stateLabel}</span>
              </span>
            </div>
          )
        })}
      </div>
    </section>
  )
}
