import type { FaultSpec, StreamFrame } from '../../api/types'
import { ALL_MODALITIES, MODALITY_META } from '../../utils/modalityMeta'

export interface MultiTrackReplayTimelineProps {
  frame: StreamFrame
  activeFault: FaultSpec | null
}

const TIMELINE_TICKS = ['T-06m', 'T-05m', 'T-04m', 'T-03m', 'T-02m', 'T-01m', 'T-0s']

export function MultiTrackReplayTimeline({
  frame,
  activeFault,
}: MultiTrackReplayTimelineProps) {
  const isRecovering = frame.modalities.some(
    (m) => m.recovery_phase === 'restoring' || m.recovery_phase === 'probation',
  )

  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold text-[#0F1B22]">
            Multi-Track Replay Timeline
          </h2>
          <p className="text-xs text-[#5B6B75]">
            Injected fault window bands, abstention events, and contextual MTConnect stream
          </p>
        </div>
        <span className="px-2 py-0.5 rounded bg-[#FFF7ED] border border-[#F5921E]/40 font-mono text-[10px] font-semibold text-[#B45309]">
          100 Hz SYNC REPLAY
        </span>
      </div>

      {/* Physical Tracks + MTConnect Context Track */}
      <div className="space-y-2.5">
        {ALL_MODALITIES.map((mod) => {
          const meta = MODALITY_META[mod]
          const status = frame.modalities.find((m) => m.modality === mod)
          const faultOnTrack = activeFault && activeFault.modality === mod

          return (
            <div
              key={mod}
              className={`rounded-lg border p-2.5 ${
                !meta.isPhysical
                  ? 'bg-[#F8FAFC] border-dashed border-[#7A8791]/60'
                  : 'bg-white border-[#E6E9EC]'
              }`}
            >
              <div className="flex items-center justify-between text-[11px] font-mono mb-1.5">
                <span className="font-semibold text-[#0F1B22]">
                  {!meta.isPhysical
                    ? 'MTConnect (Context)'
                    : `${meta.shortLabel} [${meta.unit}]`}
                </span>
                <span className="text-[#5B6B75]">
                  {faultOnTrack
                    ? `Injected: ${activeFault.type} (sev ${activeFault.severity.toFixed(2)})`
                    : !meta.isPhysical
                      ? `Feed ${frame.machine.feed_mm_min} mm/min`
                      : `Phase: ${status?.recovery_phase ?? 'healthy'}`}
                </span>
              </div>

              <div className="relative h-7 rounded bg-[#F1F5F9] overflow-hidden">
                {faultOnTrack && (
                  <div
                    className="absolute inset-y-0 left-[34%] w-[28%] bg-[#D64545]/20 border-x border-[#D64545]"
                    title={`Fault band ${activeFault.type}`}
                  />
                )}
                {frame.trust.abstained && (
                  <div
                    className="absolute inset-y-0 left-[44%] w-[16%] bg-slate-800/30 border-x border-slate-700"
                    title="Abstention guard active"
                  />
                )}
                <div
                  className="absolute top-1/2 -translate-y-1/2 left-2 right-2 h-0.5"
                  style={{
                    backgroundColor: !meta.isPhysical ? undefined : meta.color,
                    borderTop: !meta.isPhysical ? '2px dashed #7A8791' : undefined,
                  }}
                />
              </div>
            </div>
          )
        })}
      </div>

      {/* Screen 3 fix: Legend pills positioned cleanly ABOVE x-axis ticks */}
      <div className="pt-1 space-y-2">
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-slate-800 text-white">
            <span className="w-2 h-2 rounded-full bg-[#D64545]" />
            Abstained {frame.trust.abstained ? '(Active)' : '(Marker)'}
          </span>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#D7F2EA] text-[#0E7C7B] border border-[#0E7C7B]/30">
            <span className="w-2 h-2 rounded-full bg-[#0E7C7B]" />
            Restoring {isRecovering ? '(Active)' : '(Ramp)'}
          </span>
        </div>

        <div className="flex items-center justify-between pt-2 border-t border-[#E6E9EC] text-[10px] font-mono text-[#5B6B75]">
          {TIMELINE_TICKS.map((tick) => (
            <span key={tick}>{tick}</span>
          ))}
        </div>
      </div>
    </section>
  )
}
