import type { FailureType, FaultSpec, Modality } from '../../api/types'
import {
  CORE_FAULT_TYPES,
  MODALITY_META,
  PHYSICAL_MODALITIES,
} from '../../utils/modalityMeta'

export interface FaultInjectionBuilderProps {
  spec: FaultSpec
  onChange: (next: FaultSpec) => void
  onRun: () => void
  onClear: () => void
  busy: boolean
  activeFaultId: string | null
  statusMessage: string | null
}

const ALL_FAULTS_WITH_ADVANCED: readonly FailureType[] = [
  ...CORE_FAULT_TYPES,
  'intermittent',
  'contradiction',
]

export function FaultInjectionBuilder({
  spec,
  onChange,
  onRun,
  onClear,
  busy,
  activeFaultId,
  statusMessage,
}: FaultInjectionBuilderProps) {
  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-bold text-[#0F1B22]">Fault Builder</h2>
        <span className="px-2 py-0.5 rounded bg-[#F8FAFC] border border-[#E6E9EC] font-mono text-[10px] text-[#5B6B75]">
          Seeded Replay Fault
        </span>
      </div>

      {/* Physical Target Modality Pills — flex-wrap + generous px-3 padding */}
      <div>
        <span className="block text-[11px] font-mono uppercase tracking-wider text-[#5B6B75] mb-2">
          Target Modality
        </span>
        <div
          id="targetModalityGroup"
          role="radiogroup"
          aria-label="Target physical modality"
          className="flex flex-wrap gap-2"
        >
          {PHYSICAL_MODALITIES.map((mod: Modality) => {
            const active = spec.modality === mod
            const meta = MODALITY_META[mod]
            return (
              <button
                key={mod}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => onChange({ ...spec, modality: mod })}
                className={`px-3 py-2 rounded-lg text-xs font-medium inline-flex items-center gap-2 border transition-colors ${
                  active
                    ? 'bg-[#0E7C7B] text-white border-[#0E7C7B]'
                    : 'bg-[#F8FAFC] text-[#0F1B22] border-[#E6E9EC] hover:bg-[#F1F5F9]'
                }`}
              >
                <span>{meta.shortLabel}</span>
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: active ? '#D7F2EA' : meta.color }}
                />
              </button>
            )
          })}
        </div>
        <p className="mt-2 text-[11px] font-mono text-[#5B6B75] leading-snug">
          MTConnect provides contextual machine metadata, not a physical sensor signal.
        </p>
      </div>

      {/* Fault Archetype Pills */}
      <div>
        <span className="block text-[11px] font-mono uppercase tracking-wider text-[#5B6B75] mb-2">
          Fault Type
        </span>
        <div className="flex flex-wrap gap-1.5">
          {ALL_FAULTS_WITH_ADVANCED.map((ft) => {
            const active = spec.type === ft
            return (
              <button
                key={ft}
                type="button"
                onClick={() => onChange({ ...spec, type: ft })}
                className={`px-2.5 py-1.5 rounded-md text-xs font-mono capitalize border transition-colors ${
                  active
                    ? 'bg-[#0B2A33] text-white border-[#0B2A33]'
                    : 'bg-white text-[#0F1B22] border-[#E6E9EC] hover:bg-[#F8FAFC]'
                }`}
              >
                {ft}
              </button>
            )
          })}
        </div>
      </div>

      {/* Severity Discrete Selector ({0.5, 1.0}) matching hardened backend schema */}
      <div>
        <div className="flex items-center justify-between text-xs font-mono mb-1.5">
          <label htmlFor="fault-severity" className="text-[#475569]">
            Severity
          </label>
          <strong className="text-[#0F1B22]">{spec.severity.toFixed(1)}</strong>
        </div>
        <div className="grid grid-cols-2 gap-2">
          {[0.5, 1.0].map((val) => {
            const active = Math.abs(spec.severity - val) < 0.01
            return (
              <button
                key={val}
                type="button"
                onClick={() => onChange({ ...spec, severity: val })}
                className={`py-1.5 rounded-md text-xs font-mono font-semibold border transition-colors ${
                  active
                    ? 'bg-[#0E7C7B] text-white border-[#0E7C7B]'
                    : 'bg-white text-[#0F1B22] border-[#E6E9EC] hover:bg-[#F8FAFC]'
                }`}
              >
                {val === 0.5 ? '0.5 (Medium)' : '1.0 (Full)'}
              </button>
            )
          })}
        </div>
        <input
          id="fault-severity"
          type="range"
          min={0.5}
          max={1.0}
          step={0.5}
          value={spec.severity >= 0.75 ? 1.0 : 0.5}
          onChange={(e) => onChange({ ...spec, severity: Number(e.target.value) })}
          className="sr-only"
          aria-label="Fault severity selector"
        />
      </div>

      {/* Timing & Seed */}
      <div className="grid grid-cols-3 gap-2 text-xs font-mono">
        <div>
          <label htmlFor="fault-start" className="block text-[10px] text-[#5B6B75] mb-1">
            Start (s)
          </label>
          <input
            id="fault-start"
            type="number"
            min={0}
            value={spec.start_s}
            onChange={(e) => onChange({ ...spec, start_s: Number(e.target.value) })}
            className="w-full h-8 px-2 rounded-lg border border-[#E6E9EC] bg-white text-[#0F1B22]"
          />
        </div>
        <div>
          <label htmlFor="fault-duration" className="block text-[10px] text-[#5B6B75] mb-1">
            Duration (s)
          </label>
          <input
            id="fault-duration"
            type="number"
            min={1}
            value={spec.duration_s ?? 30}
            onChange={(e) =>
              onChange({
                ...spec,
                duration_s: e.target.value === '' ? null : Number(e.target.value),
              })
            }
            className="w-full h-8 px-2 rounded-lg border border-[#E6E9EC] bg-white text-[#0F1B22]"
          />
        </div>
        <div>
          <label htmlFor="fault-seed" className="block text-[10px] text-[#5B6B75] mb-1">
            Seed
          </label>
          <input
            id="fault-seed"
            type="number"
            value={spec.seed}
            onChange={(e) => onChange({ ...spec, seed: Number(e.target.value) })}
            className="w-full h-8 px-2 rounded-lg border border-[#E6E9EC] bg-white text-[#0F1B22]"
          />
        </div>
      </div>

      {/* Primary Actions */}
      <div className="flex items-center gap-2 pt-1">
        <button
          type="button"
          onClick={onRun}
          disabled={busy}
          className="flex-1 h-9 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] disabled:opacity-50 text-white text-xs font-semibold"
        >
          {busy ? 'Running...' : 'Run'}
        </button>
        <button
          type="button"
          onClick={onClear}
          disabled={busy}
          className="h-9 px-4 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] text-[#0F1B22] text-xs font-semibold"
        >
          Clear
        </button>
      </div>

      {activeFaultId && (
        <div className="text-[11px] font-mono text-[#0E7C7B]">
          Active Fault ID: <strong>{activeFaultId}</strong>
        </div>
      )}
      {statusMessage && (
        <p className="text-[11px] font-mono text-[#5B6B75]">{statusMessage}</p>
      )}
    </section>
  )
}
