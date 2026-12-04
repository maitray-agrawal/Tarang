import type { Source } from '../api/types'

export type SourceOriginValue = Source | 'synthetic_dev'

export interface SourceBadgeProps {
  dataOrigin: SourceOriginValue
  syntheticDev?: boolean
  offlineRecording?: boolean
}

export function SourceBadge({
  dataOrigin,
  syntheticDev = false,
  offlineRecording = false,
}: SourceBadgeProps) {
  if (syntheticDev || dataOrigin === 'synthetic_dev') {
    return (
      <span
        data-testid="stream-origin-badge"
        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-bold bg-[#FEF2F2] text-[#991B1B] border border-[#D64545]/45"
        title="Simulated synthetic_dev backend/fixture telemetry (not real machining sensor data)"
      >
        <span className="w-1.5 h-1.5 rounded-full bg-[#D64545]" />
        DEV DATA
      </span>
    )
  }

  if (offlineRecording) {
    return (
      <span
        data-testid="stream-origin-badge"
        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/45"
        title="Pre-recorded real backend frames replayed offline (backend API unreachable after 10s)"
      >
        <span className="w-1.5 h-1.5 rounded-full bg-[#F5921E]" />
        Recorded demo session (offline)
      </span>
    )
  }

  const isLive = dataOrigin === 'live'
  return (
    <span
      data-testid="stream-origin-badge"
      className={
        isLive
          ? 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-[#D7F2EA] text-[#0A5C5B] border border-[#0E7C7B]/30'
          : 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-mono font-semibold bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/40'
      }
    >
      <span
        className={
          isLive
            ? 'w-1.5 h-1.5 rounded-full bg-[#0E7C7B]'
            : 'w-1.5 h-1.5 rounded-full bg-[#F5921E]'
        }
      />
      {isLive ? 'LIVE' : 'REPLAY'}
    </span>
  )
}
