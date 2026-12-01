import type { ModalityStatus, SystemEvent, TrustEnvelope } from '../../api/types'
import {
  formatMachineState,
  getUncertaintyBand,
  isPhysicalModality,
  PHYSICAL_MODALITIES,
} from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon, InfoIcon } from '../Icons'

export interface KPIRowProps {
  trust: TrustEnvelope
  modalities: ModalityStatus[]
  events: SystemEvent[]
}

export function KPIRow({ trust, modalities, events }: KPIRowProps) {
  const physicalStatuses = modalities.filter((m) => isPhysicalModality(m.modality))
  const observedPhysicalCount = physicalStatuses.filter(
    (m) => m.availability === 'observed',
  ).length
  const uncertaintyBand = getUncertaintyBand(trust.uncertainty)
  const latestEvent = events[0]

  return (
    <section
      aria-label="Key Performance Indicators"
      className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4"
    >
      {/* 1. Machine State */}
      <div
        className={`tarang-card p-4 flex flex-col justify-between ${
          trust.abstained ? 'bg-abstained-hatch text-white border-slate-700' : ''
        }`}
      >
        <div className="flex items-center justify-between">
          <span
            className={`text-[11px] font-mono uppercase tracking-wider font-medium ${
              trust.abstained ? 'text-slate-300' : 'text-[#5B6B75]'
            }`}
          >
            Machine State
          </span>
          <span
            className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
              trust.abstained
                ? 'bg-[#D64545] text-white'
                : trust.inferred_count > 0
                  ? 'bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40'
                  : 'bg-[#D7F2EA] text-[#0E7C7B]'
            }`}
          >
            {trust.abstained
              ? 'GUARD ACTIVE'
              : trust.inferred_count > 0
                ? 'GHOST ACTIVE'
                : 'NOMINAL'}
          </span>
        </div>

        <div className="my-2.5">
          <div
            className={`text-lg font-bold tracking-tight ${
              trust.abstained ? 'text-white' : 'text-[#0F1B22]'
            }`}
          >
            {formatMachineState(trust.state, trust.abstained)}
          </div>
          <p
            className={`text-[11px] mt-0.5 ${
              trust.abstained ? 'text-slate-200' : 'text-[#5B6B75]'
            }`}
          >
            {trust.abstained
              ? 'Insufficient physical evidence'
              : `${trust.observed_count} observed · ${trust.inferred_count} inferred`}
          </p>
        </div>
      </div>

      {/* 2. Calibrated Confidence */}
      <div className="tarang-card p-4 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-mono uppercase tracking-wider font-medium text-[#5B6B75]">
            Calibrated Confidence
          </span>
          <span className="text-[10px] font-mono text-[#5B6B75]">Max class prob</span>
        </div>
        <div className="my-2">
          <div className="text-2xl font-bold font-mono text-[#0F1B22]">
            {(trust.confidence * 100).toFixed(1)}%
          </div>
          <div className="mt-2 h-2 w-full rounded-full bg-[#F1F5F9] overflow-hidden">
            <div
              className="h-full rounded-full transition-all"
              style={{
                width: `${Math.min(100, Math.max(0, trust.confidence * 100))}%`,
                backgroundColor: trust.abstained ? '#D64545' : '#0E7C7B',
              }}
            />
          </div>
        </div>
        <div className="text-[10px] text-[#5B6B75]">
          Temperature-scaled probability (separate from uncertainty)
        </div>
      </div>

      {/* 3. Ensemble Uncertainty */}
      <div className="tarang-card p-4 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-mono uppercase tracking-wider font-medium text-[#5B6B75]">
            Ensemble Uncertainty
          </span>
          <span
            title="Normalized ensemble predictive entropy (0.00-1.00), independent of calibrated confidence."
            aria-label="Uncertainty definition"
            className="text-[#5B6B75] cursor-help"
          >
            <InfoIcon className="w-3.5 h-3.5" />
          </span>
        </div>
        <div className="my-2 flex items-baseline justify-between gap-2">
          <span className="text-2xl font-bold font-mono text-[#0F1B22]">
            {trust.uncertainty.toFixed(2)}
          </span>
          <span
            className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${uncertaintyBand.toneClass}`}
          >
            {uncertaintyBand.label}
          </span>
        </div>
        <div className="text-[10px] text-[#5B6B75]">
          Normalized entropy (0.00–1.00) · Gate ≤ 0.50
        </div>
      </div>

      {/* 4. Active Physical Modalities */}
      <div className="tarang-card p-4 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-mono uppercase tracking-wider font-medium text-[#5B6B75]">
            Active Modalities
          </span>
          <span className="text-[10px] font-mono text-[#5B6B75]">Physical sensors</span>
        </div>
        <div className="my-2 flex items-baseline justify-between gap-2">
          <span className="text-2xl font-bold font-mono text-[#0F1B22]">
            {observedPhysicalCount} / {PHYSICAL_MODALITIES.length}
          </span>
          <div className="flex items-center gap-1.5">
            {PHYSICAL_MODALITIES.map((mod) => {
              const status = physicalStatuses.find((s) => s.modality === mod)
              const ok = status?.availability === 'observed'
              const restoring = status?.recovery_phase === 'restoring'
              return (
                <span
                  key={mod}
                  className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-semibold border ${
                    ok
                      ? 'bg-[#D7F2EA] text-[#0E7C7B] border-[#0E7C7B]/30'
                      : restoring
                        ? 'bg-[#F0FDFA] text-[#0E7C7B] border-[#0E7C7B]'
                        : 'bg-[#FEF2F2] text-[#D64545] border-[#D64545]/40'
                  }`}
                >
                  {mod === 'vibration' ? 'VIB' : mod === 'acoustic' ? 'AE' : 'CUR'}
                </span>
              )
            })}
          </div>
        </div>
        <div className="text-[10px] text-[#5B6B75]">
          MTConnect excluded (contextual telemetry only)
        </div>
      </div>

      {/* 5. Data Status & Last Event */}
      <div className="tarang-card p-4 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <span className="text-[11px] font-mono uppercase tracking-wider font-medium text-[#5B6B75]">
            Data Status
          </span>
          <span className="text-[10px] font-mono text-[#5B6B75]">Provenance split</span>
        </div>
        <div className="my-2 flex items-center gap-2 font-mono text-xs">
          <span className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#D7F2EA] text-[#0E7C7B] font-semibold">
            <CheckCircleIcon className="w-3.5 h-3.5" />
            Observed: {trust.observed_count}
          </span>
          <span className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40 font-semibold">
            <DiamondIcon className="w-3 h-3" />
            Inferred: {trust.inferred_count}
          </span>
        </div>
        <div className="text-[10px] font-mono text-[#5B6B75] truncate" title={latestEvent?.message}>
          {latestEvent ? `Last: ${latestEvent.message}` : 'Last: Awaiting replay event'}
        </div>
      </div>
    </section>
  )
}
