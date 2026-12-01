import type { MachineInfo } from '../../api/types'

export interface MachineContextRowProps {
  machine: MachineInfo
  runId: string
  windowId: string
}

export function MachineContextRow({
  machine,
  runId,
  windowId,
}: MachineContextRowProps) {
  return (
    <section
      aria-label="Machine Context Telemetry"
      className="tarang-card px-4 py-3 flex flex-wrap items-center justify-between gap-4"
    >
      <div className="flex flex-wrap items-center gap-6 text-xs">
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-[#5B6B75] block">
            Spindle Speed
          </span>
          <span className="font-mono font-bold text-sm text-[#0F1B22]">
            {machine.spindle_rpm.toLocaleString()} RPM
          </span>
        </div>
        <div className="h-7 w-px bg-[#E6E9EC]" aria-hidden="true" />
        <div>
          <span className="text-[10px] font-mono uppercase tracking-wider text-[#5B6B75] block">
            Feed Rate
          </span>
          <span className="font-mono font-bold text-sm text-[#0F1B22]">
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

      <div className="flex items-center gap-2 text-[11px] font-mono text-[#5B6B75]">
        <span className="px-2 py-1 rounded-md bg-[#F8FAFC] border border-[#E6E9EC]">
          Run: <strong className="text-[#0F1B22]">{runId}</strong>
        </span>
        <span className="px-2 py-1 rounded-md bg-[#F8FAFC] border border-[#E6E9EC]">
          Window: <strong className="text-[#0F1B22]">{windowId}</strong>
        </span>
      </div>
    </section>
  )
}
