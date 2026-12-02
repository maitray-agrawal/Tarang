import type { ModalityStatus } from '../../api/types'
import {
  computeSignalStats,
  formatFailureType,
  isPhysicalModality,
  MODALITY_META,
} from '../../utils/modalityMeta'
import { DiamondIcon, InfoIcon } from '../Icons'

export interface SignalDNACardProps {
  status: ModalityStatus
  samples: number[] | undefined
}

function buildSparkline(samples: number[]): string {
  if (samples.length === 0) return 'M 0 18 L 120 18'
  const minVal = Math.min(...samples)
  const maxVal = Math.max(...samples)
  const span = Math.max(maxVal - minVal, 1e-4)
  return samples
    .map((v, i) => {
      const x = samples.length === 1 ? 120 : (i / (samples.length - 1)) * 120
      const y = 32 - ((v - minVal) / span) * 28
      return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
    })
    .join(' ')
}

export function SignalDNACard({ status, samples }: SignalDNACardProps) {
  const meta = MODALITY_META[status.modality]
  const physical = isPhysicalModality(status.modality)
  const stats = computeSignalStats(samples)
  const spark = buildSparkline(samples ?? [])

  return (
    <div
      className={`tarang-card p-4 space-y-3 ${
        !physical ? 'border-dashed border-[#7A8791] bg-[#F8FAFC]' : ''
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-1.5">
            <span
              className="w-2.5 h-2.5 rounded-full"
              style={{ backgroundColor: meta.color }}
            />
            <h3 className="text-sm font-bold text-[#0F1B22]">{meta.shortLabel}</h3>
          </div>
          <p className="text-[11px] font-mono text-[#5B6B75]">
            {physical ? meta.sensorTag : 'Context Stream (Not a physical sensor)'}
          </p>
        </div>

        {!physical ? (
          <span className="px-2 py-0.5 rounded bg-[#E2E8F0] text-[#475569] font-mono text-[10px] font-semibold">
            Context
          </span>
        ) : status.provenance === 'inferred' ? (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40 font-mono text-[10px] font-semibold">
            <DiamondIcon className="w-2.5 h-2.5" />
            Inferred
          </span>
        ) : (
          <span className="px-2 py-0.5 rounded bg-[#D7F2EA] text-[#0E7C7B] font-mono text-[10px] font-semibold">
            {formatFailureType(status.failure_type)}
          </span>
        )}
      </div>

      <div className="flex items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-1 text-[10px] font-mono uppercase text-[#5B6B75]">
            <span>{physical ? 'Sensor health' : 'Context Sync'}</span>
            {physical && (
              <span
                title="Health score from the Signal DNA fault detector (0.00-1.00), not the probability that the machine state prediction is correct."
                aria-label="Sensor health tooltip"
                className="cursor-help"
              >
                <InfoIcon className="w-3 h-3" />
              </span>
            )}
          </div>
          <div className="text-xl font-bold font-mono text-[#0F1B22]">
            {status.reliability.toFixed(2)}
          </div>
        </div>
        <svg viewBox="0 0 120 36" className="w-28 h-9 shrink-0" aria-label={`${meta.shortLabel} DNA sparkline`}>
          <path
            d={spark}
            fill="none"
            stroke={status.provenance === 'inferred' ? '#F5921E' : meta.color}
            strokeWidth="1.75"
            strokeDasharray={!physical ? '4 3' : undefined}
          />
        </svg>
      </div>

      <div className="grid grid-cols-3 gap-1.5 pt-2 border-t border-[#E6E9EC] text-[10px] font-mono">
        <div className="rounded bg-[#F8FAFC] px-2 py-1">
          <div className="text-[#5B6B75]">RMS</div>
          <div className="font-semibold text-[#0F1B22]">{stats.rms.toFixed(2)}</div>
        </div>
        <div className="rounded bg-[#F8FAFC] px-2 py-1">
          <div className="text-[#5B6B75]">Drift</div>
          <div className="font-semibold text-[#0F1B22]">{stats.driftProxy.toFixed(2)}</div>
        </div>
        <div className="rounded bg-[#F8FAFC] px-2 py-1">
          <div className="text-[#5B6B75]">Freshness</div>
          <div className="font-semibold text-[#0F1B22]">
            {status.availability === 'missing' ? 'Stale' : 'Synced'}
          </div>
        </div>
      </div>
    </div>
  )
}
