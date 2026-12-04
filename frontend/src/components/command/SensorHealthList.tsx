import type { Modality, ModalityStatus, RecoveryStatusItem } from '../../api/types'
import {
  formatFailureType,
  getHealthChipClasses,
  getHealthChipLabel,
  isPhysicalModality,
  MODALITY_META,
} from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon } from '../Icons'
import { StatusChip, type UiVariant } from '../StatusChip'
import { TermTooltip } from '../TermTooltip'

export interface SensorHealthListProps {
  modalities: ModalityStatus[]
  recoveryStatus?: RecoveryStatusItem[]
  onReconnect?: (modality: Modality) => void
  variant?: UiVariant
  errorMessage?: string | null
}

export function SensorHealthList({
  modalities,
  recoveryStatus = [],
  onReconnect,
  variant = 'healthy',
  errorMessage,
}: SensorHealthListProps) {
  if (variant === 'loading') {
    return (
      <section
        aria-label="Sensor Health & Degradation Status"
        data-variant="loading"
        className="tarang-card p-5 space-y-3"
      >
        <div className="flex items-center justify-between">
          <div className="h-4 w-48 rounded bg-[#E6E9EC] animate-pulse" />
          <StatusChip variant="loading" />
        </div>
        {Array.from({ length: 4 }).map((_, idx) => (
          <div key={idx} className="h-14 rounded-xl bg-[#F8FAFC] animate-pulse" />
        ))}
      </section>
    )
  }

  if (variant === 'error') {
    return (
      <section
        aria-label="Sensor Health & Degradation Status"
        data-variant="error"
        className="tarang-card p-5 border-[#D64545]/45 bg-[#FEF2F2]/60 space-y-2"
      >
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#991B1B]">
            Sensor Health &amp; Degradation Status
          </h3>
          <StatusChip variant="error" />
        </div>
        <p className="text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Unable to fetch sensor health status from API.'}
        </p>
      </section>
    )
  }

  if (variant === 'empty' || modalities.length === 0) {
    return (
      <section
        aria-label="Sensor Health & Degradation Status"
        data-variant="empty"
        className="tarang-card p-5 bg-[#F8FAFC] space-y-2"
      >
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#0F1B22]">
            Sensor Health &amp; Degradation Status
          </h3>
          <StatusChip variant="empty" />
        </div>
        <p className="text-xs font-mono text-[#5B6B75]">
          No sensor channel telemetry available for the active replay window.
        </p>
      </section>
    )
  }

  return (
    <section
      data-variant={variant}
      className="tarang-card p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="text-sm font-bold text-[#0F1B22]">
              Sensor Health &amp; Degradation Status
            </h3>
            {variant !== 'healthy' && <StatusChip variant={variant} />}
          </div>
          {/* Never label replay telemetry as "Live" */}
          <p className="text-xs font-mono text-[#5B6B75]">
            Replay physical telemetry channel validation &amp; fault diagnostics
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
          {['OK', 'DEGRADED', 'FAILED', 'RECOVERING', 'CONTEXT'].map((tag) => (
            <span
              key={tag}
              className={`px-2 py-0.5 rounded-full ${getHealthChipClasses(tag)}`}
            >
              {tag}
            </span>
          ))}
        </div>
      </div>

      {/* Responsive flex/grid rows (no horizontal-clipping table) */}
      <div role="list" aria-label="Sensor health status rows" className="space-y-2.5">
        {modalities.map((item) => {
          const meta = MODALITY_META[item.modality]
          const physical = isPhysicalModality(item.modality)
          const chipLabel = getHealthChipLabel(item)
          const inferred = item.provenance === 'inferred'
          const canReconnect =
            Boolean(onReconnect) &&
            physical &&
            (item.recovery_phase === 'failed' || item.availability === 'missing')

          const recItem = recoveryStatus.find((r) => r.modality === item.modality)
          const latencyTag =
            item.recovery_phase === 'healthy' &&
            recItem?.latency_ms !== null &&
            recItem?.latency_ms !== undefined
              ? ` · Latency: ${recItem.latency_ms.toFixed(1)} ms`
              : ''

          return (
            <div
              key={item.modality}
              role="listitem"
              className={`rounded-xl border p-3.5 flex flex-wrap items-center justify-between gap-4 ${
                !physical
                  ? 'bg-[#F8FAFC] border-dashed border-[#7A8791]/50'
                  : inferred
                    ? 'bg-[#FFF7ED]/60 border-[#F5921E]/40'
                    : 'bg-white border-[#E6E9EC]'
              }`}
            >
              <div className="min-w-[220px] flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className="w-2.5 h-2.5 rounded-full shrink-0"
                    style={{ backgroundColor: meta.color }}
                  />
                  <span className="inline-flex items-center gap-1 font-semibold text-sm text-[#0F1B22]">
                    {meta.label}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${getHealthChipClasses(
                      chipLabel,
                    )}`}
                  >
                    {chipLabel}
                  </span>
                </div>
                <div className="mt-1 text-[11px] font-mono text-[#475569] inline-flex flex-wrap items-center gap-1">
                  <span>
                    {meta.sensorTag} · Fault: {formatFailureType(item.failure_type)} · Phase:{' '}
                    {item.recovery_phase}
                    {latencyTag}
                  </span>
                  <TermTooltip term="recoveryPhases" />
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-4">
                {physical ? (
                  inferred ? (
                    <span className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#FFEDD5] text-[#B45309] border border-[#F5921E]/40 text-[11px] font-mono font-semibold">
                      <DiamondIcon className="w-3 h-3" />
                      Ghost Inferred
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#D7F2EA] text-[#0A5C5B] text-[11px] font-mono font-semibold">
                      <CheckCircleIcon className="w-3.5 h-3.5" />
                      Observed
                    </span>
                  )
                ) : (
                  <span className="px-2 py-1 rounded-md bg-[#E2E8F0] text-[#475569] text-[11px] font-mono">
                    Context Only
                  </span>
                )}

                <div className="w-36">
                  <div className="flex items-center justify-between text-[11px] font-mono mb-1">
                    <span className="inline-flex items-center gap-1 text-[#475569]">
                      <span>{physical ? 'Sensor health' : 'Context sync'}</span>
                      {physical && (
                        <TermTooltip
                          term="sensorHealth"
                          ariaLabel="Sensor health tooltip"
                        />
                      )}
                    </span>
                    <span className="font-semibold text-[#0F1B22]">
                      {item.reliability.toFixed(2)}
                    </span>
                  </div>
                  <div className="w-full h-2 rounded-full bg-[#F1F5F9] overflow-hidden">
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${Math.min(100, Math.max(0, item.reliability * 100))}%`,
                        backgroundColor: !physical
                          ? '#7A8791'
                          : item.reliability < 0.3
                            ? '#D64545'
                            : item.reliability < 0.75
                              ? '#F5921E'
                              : '#0E7C7B',
                      }}
                    />
                  </div>
                </div>

                {canReconnect && onReconnect ? (
                  <button
                    type="button"
                    onClick={() => onReconnect(item.modality)}
                    className="px-2.5 py-1.5 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-[11px] font-semibold"
                  >
                    Reconnect
                  </button>
                ) : null}
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
