import type { GhostStatus, ModalityStatus } from '../../api/types'
import { ALL_MODALITIES, MODALITY_META } from '../../utils/modalityMeta'
import { DiamondIcon } from '../Icons'

export interface MultiModalSignalViewProps {
  signals: Record<string, number[]>
  modalities: ModalityStatus[]
  ghost: GhostStatus | null
  abstained: boolean
}

function samplesToSvgPath(samples: number[], width: number, height: number): string {
  if (samples.length === 0) {
    const midY = height / 2
    return `M 0 ${midY} L ${width} ${midY}`
  }
  const minVal = Math.min(...samples)
  const maxVal = Math.max(...samples)
  const span = Math.max(maxVal - minVal, 1e-4)
  return samples
    .map((val, idx) => {
      const x = samples.length === 1 ? width : (idx / (samples.length - 1)) * width
      const norm = (val - minVal) / span
      const y = height - 6 - norm * (height - 12)
      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
    })
    .join(' ')
}

export function MultiModalSignalView({
  signals,
  modalities,
  ghost,
  abstained,
}: MultiModalSignalViewProps) {
  const anyInferred = modalities.some((m) => m.provenance === 'inferred')

  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-[#0F1B22]">
            Multi-Modal Signal Stream
          </h2>
          <p className="text-xs text-[#5B6B75]">
            100 Hz synchronized replay buffer · 3 physical sensors + MTConnect controller context
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
          {abstained ? (
            <span className="px-2.5 py-1 rounded-full bg-abstained-hatch text-white font-semibold">
              WINDOW STATE: ABSTAINED
            </span>
          ) : anyInferred || ghost?.inferred ? (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40 font-semibold">
              <DiamondIcon className="w-3 h-3" />
              Ghost Channel Active ({ghost?.modality ?? 'inferred'})
            </span>
          ) : (
            <span className="px-2.5 py-1 rounded-full bg-[#D7F2EA] text-[#0E7C7B] font-semibold">
              All Physical Channels Observed
            </span>
          )}
        </div>
      </div>

      <div className="space-y-3">
        {ALL_MODALITIES.map((modKey) => {
          const meta = MODALITY_META[modKey]
          const status = modalities.find((m) => m.modality === modKey)
          const rawSamples = signals[modKey] ?? []
          const isMissingOrFailed =
            meta.isPhysical &&
            (status?.availability === 'missing' || status?.recovery_phase === 'failed')
          const isInferred = status?.provenance === 'inferred'
          const isRestoring = status?.recovery_phase === 'restoring'
          const path = samplesToSvgPath(rawSamples, 640, 56)

          return (
            <div
              key={modKey}
              className={`rounded-xl border p-3 ${
                !meta.isPhysical
                  ? 'bg-[#F8FAFC] border-dashed border-[#7A8791]/50'
                  : isMissingOrFailed
                    ? 'bg-[#FEF2F2]/50 border-[#D64545]/35'
                    : isRestoring
                      ? 'bg-[#F0FDFA] border-[#0E7C7B]/40'
                      : 'bg-white border-[#E6E9EC]'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5 text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className="w-2.5 h-2.5 rounded-full"
                    style={{ backgroundColor: meta.color }}
                  />
                  <span className="font-semibold text-[#0F1B22]">{meta.label}</span>
                  <span className="text-[11px] font-mono text-[#5B6B75]">
                    [{meta.unit}]
                  </span>
                </div>

                <div className="flex items-center gap-2 font-mono text-[11px]">
                  {!meta.isPhysical ? (
                    <span className="px-2 py-0.5 rounded bg-[#E2E8F0] text-[#475569]">
                      CONTEXT ONLY
                    </span>
                  ) : isInferred ? (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40 font-semibold">
                      <DiamondIcon className="w-2.5 h-2.5" />
                      INFERRED (GHOST CHANNEL)
                    </span>
                  ) : isRestoring ? (
                    <span className="px-2 py-0.5 rounded bg-[#D7F2EA] text-[#0E7C7B] font-semibold">
                      RESTORING HANDSHAKE
                    </span>
                  ) : (
                    <span className="px-2 py-0.5 rounded bg-[#D7F2EA] text-[#0E7C7B] font-semibold">
                      PHYSICAL OBSERVED
                    </span>
                  )}
                </div>
              </div>

              <div className="relative h-14 w-full overflow-hidden rounded-lg bg-[#F8FAFC] border border-[#E6E9EC]">
                <svg
                  viewBox="0 0 640 56"
                  preserveAspectRatio="none"
                  className="w-full h-full"
                  aria-label={`${meta.shortLabel} replay signal track`}
                >
                  {/* Shaded fault window when degraded or missing */}
                  {(isMissingOrFailed || status?.availability === 'degraded') && (
                    <rect
                      x="380"
                      y="0"
                      width="260"
                      height="56"
                      fill={isMissingOrFailed ? '#D64545' : '#F5921E'}
                      fillOpacity="0.12"
                    />
                  )}
                  <line
                    x1="0"
                    y1="28"
                    x2="640"
                    y2="28"
                    stroke="#E6E9EC"
                    strokeWidth="1"
                  />
                  <path
                    d={path}
                    fill="none"
                    stroke={isInferred ? '#F5921E' : meta.color}
                    strokeWidth={meta.isPhysical ? 2 : 1.75}
                    strokeDasharray={!meta.isPhysical || isInferred ? '6 4' : undefined}
                  />
                </svg>
                {rawSamples.length === 0 && (
                  <div className="absolute inset-0 flex items-center justify-center text-[11px] font-mono text-[#5B6B75]">
                    No buffered signal samples in current frame
                  </div>
                )}
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
