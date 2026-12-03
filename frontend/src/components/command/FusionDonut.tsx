import type { ModalityStatus } from '../../api/types'
import { isPhysicalModality, MODALITY_META } from '../../utils/modalityMeta'
import { StatusChip, type UiVariant } from '../StatusChip'
import { TermTooltip } from '../TermTooltip'

export interface FusionDonutProps {
  modalities: ModalityStatus[]
  variant?: UiVariant
  errorMessage?: string | null
}

export function FusionDonut({
  modalities,
  variant = 'healthy',
  errorMessage,
}: FusionDonutProps) {
  if (variant === 'loading') {
    return (
      <section data-variant="loading" className="tarang-card p-5 h-52 animate-pulse bg-white/80" />
    )
  }

  if (variant === 'error') {
    return (
      <section
        data-variant="error"
        className="tarang-card p-5 border-[#D64545]/45 bg-[#FEF2F2]/60 space-y-2"
      >
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#991B1B]">Fusion Contribution</h3>
          <StatusChip variant="error" />
        </div>
        <p className="text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Fusion weight vector unavailable.'}
        </p>
      </section>
    )
  }

  const physical = modalities.filter((m) => isPhysicalModality(m.modality))
  if (variant === 'empty' || physical.length === 0) {
    return (
      <section data-variant="empty" className="tarang-card p-5 bg-[#F8FAFC] space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#0F1B22]">Fusion Contribution</h3>
          <StatusChip variant="empty" />
        </div>
        <p className="text-xs font-mono text-[#5B6B75]">
          No physical fusion weights reported for current window.
        </p>
      </section>
    )
  }

  const totalWeight = physical.reduce((acc, m) => acc + Math.max(0, m.weight), 0) || 1
  const radius = 44
  const circumference = 2 * Math.PI * radius
  const slices = physical.reduce<
    Array<
      ModalityStatus & {
        pct: number
        strokeDasharray: string
        strokeDashoffset: number
        color: string
      }
    >
  >((acc, item) => {
    const prevUsed = acc.reduce((sum, s) => sum + s.pct, 0)
    const pct = Math.max(0, item.weight) / totalWeight
    const segLen = pct * circumference
    const color =
      item.provenance === 'inferred'
        ? '#F5921E'
        : MODALITY_META[item.modality].color
    acc.push({
      ...item,
      pct,
      strokeDasharray: `${segLen.toFixed(2)} ${(circumference - segLen).toFixed(2)}`,
      strokeDashoffset: -prevUsed * circumference,
      color,
    })
    return acc
  }, [])

  return (
    <section data-variant={variant} className="tarang-card p-5 space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <div className="flex items-center gap-1.5">
            <h3 className="text-sm font-bold text-[#0F1B22]">
              Fusion Contribution
            </h3>
            <TermTooltip term="fusionWeight" />
          </div>
          <p className="text-xs text-[#475569]">
            Reliability-conditioned physical modality weights
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          {variant !== 'healthy' && <StatusChip variant={variant} />}
          <span className="text-[10px] font-mono text-[#5B6B75] px-2 py-0.5 rounded bg-[#F8FAFC] border border-[#E6E9EC]">
            Σ = 100%
          </span>
        </div>
      </div>

      <div className="flex items-center gap-5">
        <div className="relative w-28 h-28 shrink-0">
          <svg
            viewBox="0 0 112 112"
            className="w-full h-full -rotate-90"
            aria-label="Fusion contribution donut chart"
          >
            <circle
              cx="56"
              cy="56"
              r={radius}
              fill="none"
              stroke="#F1F5F9"
              strokeWidth="14"
            />
            {slices.map((s) => (
              <circle
                key={s.modality}
                cx="56"
                cy="56"
                r={radius}
                fill="none"
                stroke={s.color}
                strokeWidth="14"
                strokeDasharray={s.strokeDasharray}
                strokeDashoffset={s.strokeDashoffset}
              />
            ))}
          </svg>
          <div className="absolute inset-0 flex flex-col items-center justify-center text-center pointer-events-none">
            <span className="text-xs font-mono font-bold text-[#0F1B22]">
              {physical.length} Modalities
            </span>
            <span className="text-[10px] text-[#5B6B75]">Fusion</span>
          </div>
        </div>

        <div className="flex-1 space-y-2 text-xs font-mono">
          {slices.map((s) => {
            const meta = MODALITY_META[s.modality]
            return (
              <div key={s.modality} className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: s.color }}
                  />
                  <span className="text-[#0F1B22] font-medium truncate">
                    {meta.shortLabel}
                    {s.provenance === 'inferred' ? ' (Ghost)' : ''}
                  </span>
                </div>
                <span className="font-bold text-[#0F1B22]">
                  {(s.pct * 100).toFixed(0)}%
                </span>
              </div>
            )
          })}
          <div className="pt-2 border-t border-dashed border-[#E6E9EC] flex items-center justify-between text-[11px] text-[#5B6B75]">
            <span>MTConnect (Context only)</span>
            <span>0%</span>
          </div>
        </div>
      </div>
    </section>
  )
}
