import type { SystemEvent } from '../../api/types'
import { StatusChip, type UiVariant } from '../StatusChip'

export interface EventsListProps {
  events: SystemEvent[]
  variant?: UiVariant
  errorMessage?: string | null
}

export function EventsList({
  events,
  variant = 'healthy',
  errorMessage,
}: EventsListProps) {
  if (variant === 'loading') {
    return (
      <section data-variant="loading" className="tarang-card p-5 space-y-2.5">
        <div className="flex items-center justify-between">
          <div className="h-4 w-36 rounded bg-[#E6E9EC] animate-pulse" />
          <StatusChip variant="loading" />
        </div>
        {Array.from({ length: 2 }).map((_, i) => (
          <div key={i} className="h-14 rounded-xl bg-[#F8FAFC] animate-pulse" />
        ))}
      </section>
    )
  }

  if (variant === 'error') {
    return (
      <section
        data-variant="error"
        className="tarang-card p-5 border-[#D64545]/45 bg-[#FEF2F2]/60 space-y-2"
      >
        <div className="flex items-center justify-between gap-3">
          <h3 className="text-sm font-bold text-[#991B1B]">Recent Replay Events</h3>
          <StatusChip variant="error" />
        </div>
        <p className="text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Unable to load replay events log.'}
        </p>
      </section>
    )
  }

  return (
    <section data-variant={variant} className="tarang-card p-5 space-y-3">
      <div className="flex items-center justify-between gap-3">
        <h3 className="text-sm font-bold text-[#0F1B22]">Recent Replay Events</h3>
        <div className="flex items-center gap-1.5">
          {variant !== 'healthy' && <StatusChip variant={variant} />}
          <span className="px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40">
            REPLAY LOG
          </span>
        </div>
      </div>

      {variant === 'empty' || events.length === 0 ? (
        <div className="rounded-xl bg-[#F8FAFC] border border-[#E6E9EC] p-4 text-xs text-[#5B6B75] font-mono">
          No replay events recorded yet.
        </div>
      ) : (
        <ul
          tabIndex={0}
          aria-label="Replay event log entries"
          className="space-y-2 max-h-56 overflow-y-auto pr-1 rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7C7B]"
        >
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
                    <span
                      className={`px-1.5 py-0.5 rounded border font-semibold uppercase ${levelCls}`}
                    >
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
