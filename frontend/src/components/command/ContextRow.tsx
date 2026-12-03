import type { MachineInfo } from '../../api/types'
import { StatusChip, type UiVariant } from '../StatusChip'

export interface ContextRowProps {
  machine: MachineInfo | null
  runId?: string
  windowId?: string
  recordedLabel?: string | null
  variant?: UiVariant
  errorMessage?: string | null
}

export function ContextRow({
  machine,
  runId,
  windowId,
  recordedLabel,
  variant = 'healthy',
  errorMessage,
}: ContextRowProps) {
  if (variant === 'loading') {
    return (
      <section
        aria-label="Machine Context Telemetry"
        data-variant="loading"
        className="tarang-card h-14 animate-pulse bg-white/80"
      />
    )
  }

  if (variant === 'error') {
    return (
      <section
        aria-label="Machine Context Telemetry"
        data-variant="error"
        className="tarang-card px-4 py-3 border-[#D64545]/45 bg-[#FEF2F2]/60 text-xs font-mono text-[#991B1B] flex items-center justify-between"
      >
        <span>{errorMessage ?? 'Unable to load MTConnect context row.'}</span>
        <StatusChip variant="error" />
      </section>
    )
  }

  if (variant === 'empty' || !machine) {
    return (
      <section
        aria-label="Machine Context Telemetry"
        data-variant="empty"
        className="tarang-card px-4 py-3 bg-[#F8FAFC] text-xs font-mono text-[#5B6B75] flex items-center justify-between"
      >
        <span>MTConnect Context: awaiting active machine frame</span>
        <StatusChip variant="context" label="Context: Empty" />
      </section>
    )
  }

  return (
    <section
      aria-label="Machine Context Telemetry"
      data-variant={variant}
      className="tarang-card px-4 py-3 flex flex-wrap items-center justify-between gap-4 border-dashed border-[#7A8791]/45"
    >
      <div className="flex flex-wrap items-center gap-6 text-xs">
        <div className="min-w-[110px]">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[#5B6B75] block">
            Spindle Speed (Context)
          </span>
          <span className="font-mono font-bold text-sm text-[#0F1B22] tabular-nums">
            {machine.spindle_rpm.toLocaleString()} RPM
          </span>
        </div>
        <div className="h-7 w-px bg-[#E6E9EC]" aria-hidden="true" />
        <div className="min-w-[125px]">
          <span className="text-[10px] font-mono uppercase tracking-wider text-[#5B6B75] block">
            Feed Rate (Context)
          </span>
          <span className="font-mono font-bold text-sm text-[#0F1B22] tabular-nums">
            {machine.feed_mm_min.toLocaleString()} mm/min
          </span>
        </div>
        <div className="h-7 w-px bg-[#E6E9EC]" aria-hidden="true" />
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-[#5B6B75] block">
            Tool Condition
          </span>
          <span className="font-mono font-semibold text-sm text-[#0F1B22]">
            {machine.tool}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[#475569]">
        <StatusChip variant="context" label="MTConnect Context" />
        {recordedLabel ? (
          <span
            data-testid="recorded-ground-truth-chip"
            className="px-2.5 py-1 rounded-md bg-[#F0FDFA] border border-[#0E7C7B]/35 text-[#0A5C5B] font-semibold"
          >
            Recorded label (hidden from the model): {recordedLabel}
          </span>
        ) : null}
        {runId ? (
          <span className="px-2 py-1 rounded-md bg-[#F8FAFC] border border-[#E6E9EC]">
            Run: <strong className="text-[#0F1B22]">{runId}</strong>
          </span>
        ) : null}
        {windowId ? (
          <span className="px-2 py-1 rounded-md bg-[#F8FAFC] border border-[#E6E9EC]">
            Window: <strong className="text-[#0F1B22]">{windowId}</strong>
          </span>
        ) : null}
      </div>
    </section>
  )
}
