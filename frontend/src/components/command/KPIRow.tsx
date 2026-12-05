import type { ModalityStatus, SystemEvent, TrustEnvelope } from '../../api/types'
import {
  formatMachineState,
  getUncertaintyBand,
  isAvailabilityOnlyModel,
  isPhysicalModality,
  PHYSICAL_MODALITIES,
} from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon } from '../Icons'
import type { UiVariant } from '../StatusChip'
import { KpiCard } from './KpiCard'

export interface KPIRowProps {
  trust: TrustEnvelope
  modalities: ModalityStatus[]
  events: SystemEvent[]
  variant?: UiVariant
}

export function KPIRow({ trust, modalities, events, variant }: KPIRowProps) {
  const physicalStatuses = modalities.filter((m) => isPhysicalModality(m.modality))
  const observedPhysicalCount = physicalStatuses.filter(
    (m) => m.availability === 'observed',
  ).length
  const uncertaintyBand = getUncertaintyBand(trust.uncertainty)
  const latestEvent = events[0]
  const availabilityOnly = isAvailabilityOnlyModel(trust.model_version)
  const effectiveAbstained = trust.abstained || availabilityOnly

  const derivedVariant: UiVariant =
    variant ??
    (effectiveAbstained
      ? 'abstained'
      : physicalStatuses.some(
            (m) => m.recovery_phase === 'probation' || m.recovery_phase === 'restoring',
          )
        ? 'recovering'
        : physicalStatuses.some((m) => m.availability === 'missing')
          ? 'failed'
          : trust.inferred_count > 0 || physicalStatuses.some((m) => m.availability === 'degraded')
            ? 'degraded'
            : 'healthy')

  return (
    <section
      aria-label="Key Performance Indicators"
      className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4"
    >
      {/* 1. Machine State */}
      <KpiCard
        title="Machine State"
        value={formatMachineState(trust.state, trust.abstained, trust.model_version)}
        termKey={effectiveAbstained ? 'abstain' : undefined}
        badgeText={
          effectiveAbstained
            ? 'GUARD ACTIVE'
            : trust.inferred_count > 0
              ? 'GHOST ACTIVE'
              : 'NOMINAL'
        }
        variant={derivedVariant}
        subtitle={
          availabilityOnly
            ? 'Calibrated classification withheld'
            : trust.abstained
              ? 'Insufficient physical evidence'
              : `${trust.observed_count} observed · ${trust.inferred_count} inferred`
        }
      />

      {/* 2. Calibrated Confidence (separate from uncertainty) */}
      <KpiCard
        title="Calibrated Confidence"
        value={availabilityOnly ? '—' : `${(trust.confidence * 100).toFixed(1)}%`}
        termKey="confidence"
        tooltip="Calibrated maximum class probability after temperature scaling (calibrated, near-uniform in this dataset; confidence cannot rank errors)."
        variant={effectiveAbstained ? 'failed' : 'healthy'}
        subtitle={
          availabilityOnly
            ? 'Insufficient evidence: no calibrated model yet'
            : 'calibrated, near-uniform in this dataset'
        }
      >
        <div className="mt-2 h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
          <div
            className="h-full rounded-full transition-all"
            style={{
              width: availabilityOnly
                ? '0%'
                : `${Math.min(100, Math.max(0, trust.confidence * 100))}%`,
              backgroundColor: effectiveAbstained ? '#D64545' : '#0E7C7B',
            }}
          />
        </div>
      </KpiCard>

      {/* 3. Ensemble Uncertainty (0-1 normalized entropy, separate with tooltip) */}
      <KpiCard
        title="Ensemble Uncertainty"
        value={trust.uncertainty.toFixed(2)}
        badgeText={uncertaintyBand.label}
        termKey="uncertainty"
        tooltip="Normalized ensemble predictive entropy (0.00-1.00), independent of calibrated confidence."
        variant={
          trust.uncertainty > 0.5
            ? 'failed'
            : trust.uncertainty > 0.3
              ? 'degraded'
              : 'healthy'
        }
        subtitle="Normalized entropy (0.00–1.00) · Gate ≤ 0.50"
      />

      {/* 4. Active Physical Modalities */}
      <KpiCard
        title="Active Modalities"
        value={`${observedPhysicalCount} / ${PHYSICAL_MODALITIES.length}`}
        variant={
          observedPhysicalCount === PHYSICAL_MODALITIES.length
            ? 'healthy'
            : observedPhysicalCount === 0
              ? 'failed'
              : 'degraded'
        }
        subtitle="MTConnect excluded (Context stream only)"
      >
        <div className="mt-2 flex items-center gap-1.5">
          {PHYSICAL_MODALITIES.map((mod) => {
            const status = physicalStatuses.find((s) => s.modality === mod)
            const ok = status?.availability === 'observed'
            const restoring = status?.recovery_phase === 'restoring'
            return (
              <span
                key={mod}
                className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold border ${
                  ok
                    ? 'bg-[#D7F2EA] text-[#0A5C5B] border-[#0E7C7B]/30'
                    : restoring
                      ? 'bg-[#F0FDFA] text-[#0A5C5B] border-[#0E7C7B]'
                      : 'bg-[#FEF2F2] text-[#991B1B] border-[#D64545]/40'
                }`}
              >
                {mod === 'vibration' ? 'VIB' : mod === 'acoustic' ? 'AE' : 'PWR'}
              </span>
            )
          })}
        </div>
      </KpiCard>

      {/* 5. Data Status & Last Event */}
      <KpiCard
        title="Data Status"
        termKey="observedVsInferred"
        value={
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#D7F2EA] text-[#0A5C5B] font-semibold">
              <CheckCircleIcon className="w-3.5 h-3.5" />
              Observed: {trust.observed_count}
            </span>
            <span className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/40 font-semibold">
              <DiamondIcon className="w-3 h-3" />
              Inferred: {trust.inferred_count}
            </span>
          </div>
        }
        variant={trust.inferred_count > 0 ? 'degraded' : 'healthy'}
        subtitle={
          latestEvent ? `Last: ${latestEvent.message}` : 'Last: Awaiting replay event'
        }
      />
    </section>
  )
}
