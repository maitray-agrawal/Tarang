import type { SystemEvent } from '../../api/types'

export interface RecentReplayEventsCardProps {
  events: SystemEvent[]
}

export function RecentReplayEventsCard({ events }: RecentReplayEventsCardProps) {
  return (
    <section className="tarang-card p-5 space-y-3">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-bold text-[#0F1B22]">Recent Replay Events</h3>
        {/* Screen 1 fix: strictly REPLAY LOG, never LIVE LOG */}
        <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40">
          REPLAY LOG
        </span>
      </div>

      {events.length === 0 ? (
        <div className="rounded-xl bg-[#F8FAFC] border border-[#E6E9EC] p-4 text-xs text-[#5B6B75] font-mono">
          No replay events recorded yet.
        </div>
      ) : (
        <ul className="space-y-2 max-h-56 overflow-y-auto pr-1">
          {events.map((ev, idx) => {
            const levelCls =
              ev.level === 'error'
                ? 'bg-[#FEF2F2] text-[#D64545] border-[#D64545]/30'
                : ev.level === 'warn'
                  ? 'bg-[#FFF7ED] text-[#B45309] border-[#F5921E]/40'
                  : 'bg-[#F8FAFC] text-[#0E7C7B] border-[#0E7C7B]/25'
            return (
              <li
                key={`${ev.ts}-${idx}`}
                className="rounded-xl border border-[#E6E9EC] bg-white p-3 text-xs space-y-1"
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[10px]">
                  <div className="flex items-center gap-1.5">
                    <span className={`px-1.5 py-0.5 rounded border font-semibold uppercase ${levelCls}`}>
                      {ev.level}
                    </span>
                    <span className="px-1.5 py-0.5 rounded bg-[#F1F5F9] text-[#5B6B75]">
                      {ev.kind}
                    </span>
                    {ev.modality ? (
                      <span className="text-[#0F1B22] font-semibold">
                        {ev.modality}
                      </span>
                    ) : null}
                  </div>
                  <span className="text-[#5B6B75]">{ev.ts}</span>
                </div>
                <p className="text-[#0F1B22] leading-snug">{ev.message}</p>
              </li>
            )
          })}
        </ul>
      )}
    </section>
  )
}
