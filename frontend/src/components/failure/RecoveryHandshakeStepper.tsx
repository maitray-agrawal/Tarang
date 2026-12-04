import type { Modality, ModalityStatus, RecoveryStatusItem } from '../../api/types'
import { isPhysicalModality, MODALITY_META } from '../../utils/modalityMeta'

export interface RecoveryHandshakeStepperProps {
  modalities: ModalityStatus[]
  recoveryStatus: RecoveryStatusItem[]
  selectedModality: Modality
  onReconnect: (modality: Modality) => void
}

const STAGES = [
  { key: 'failed', label: '1. Failed', desc: 'Channel isolated; Ghost Channel active' },
  { key: 'probation', label: '2. Probation', desc: 'Continuity & drift gates checked' },
  { key: 'restoring', label: '3. Restoring', desc: 'Weight ramp 25 → 50 → 75 → 100%' },
  { key: 'healthy', label: '4. Healthy', desc: 'Nominal physical fusion restored' },
] as const

export function RecoveryHandshakeStepper({
  modalities,
  recoveryStatus,
  selectedModality,
  onReconnect,
}: RecoveryHandshakeStepperProps) {
  const target = isPhysicalModality(selectedModality) ? selectedModality : 'acoustic'
  const status = modalities.find((m) => m.modality === target)
  const recItem = recoveryStatus.find((r) => r.modality === target)
  const phase = recItem?.recovery_phase ?? status?.recovery_phase ?? 'healthy'
  const currentIdx = STAGES.findIndex((s) => s.key === phase)

  const checkRows = [
    { name: 'Continuity', pass: status?.availability !== 'missing' },
    { name: 'Flatline', pass: status?.failure_type !== 'flatline' },
    { name: 'Saturation / Clipping', pass: status?.failure_type !== 'saturation' },
    { name: 'Noise Variance', pass: status?.failure_type !== 'noise' },
    { name: 'Drift Bounds', pass: status?.failure_type !== 'drift' },
  ]

  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold text-[#0F1B22]">
            Recovery Handshake Protocol
          </h2>
          <p className="text-xs text-[#5B6B75]">
            {MODALITY_META[target].shortLabel} anti-flapping reconnection gate (/api/recovery/status)
          </p>
        </div>
        <button
          type="button"
          onClick={() => onReconnect(target)}
          className="px-2.5 py-1 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-[11px] font-semibold"
        >
          Reconnect
        </button>
      </div>

      {/* 4-Stage Stepper */}
      <ol className="space-y-2">
        {STAGES.map((st, idx) => {
          const active = st.key === phase
          const completed = currentIdx > idx && currentIdx !== -1
          return (
            <li
              key={st.key}
              className={`rounded-xl border p-2.5 flex items-center justify-between gap-2 text-xs ${
                active
                  ? 'border-[#0E7C7B] bg-[#F0FDFA]'
                  : completed
                    ? 'border-[#D7F2EA] bg-white'
                    : 'border-[#E6E9EC] bg-[#F8FAFC]'
              }`}
            >
              <div>
                <div className="font-mono font-bold text-[#0F1B22]">{st.label}</div>
                <div className="text-[11px] text-[#5B6B75]">{st.desc}</div>
              </div>
              <span
                className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold ${
                  active
                    ? 'bg-[#0E7C7B] text-white'
                    : completed
                      ? 'bg-[#D7F2EA] text-[#0A5C5B]'
                      : 'bg-[#E2E8F0] text-[#475569]'
                }`}
              >
                {active ? 'ACTIVE' : completed ? 'DONE' : 'PENDING'}
              </span>
            </li>
          )
        })}
      </ol>

      {/* Validation Check Rows + Measured Latency derived from /api/recovery/status */}
      <div className="space-y-1.5 pt-2 border-t border-[#E6E9EC] text-xs font-mono">
        <div className="text-[10px] uppercase tracking-wider text-[#5B6B75] font-semibold">
          Signal Integrity Checks
        </div>
        {checkRows.map((row) => (
          <div key={row.name} className="flex items-center justify-between">
            <span className="text-[#0F1B22]">{row.name}</span>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                row.pass
                  ? 'bg-[#D7F2EA] text-[#0A5C5B]'
                  : 'bg-[#FEF2F2] text-[#991B1B]'
              }`}
            >
              {row.pass ? 'PASS' : 'FAIL'}
            </span>
          </div>
        ))}
        <div className="pt-1.5 flex items-center justify-between text-[11px]">
          <span className="text-[#5B6B75]">Ghost Cross-Check MSE</span>
          <strong className="text-[#0F1B22]">
            {recItem?.ghost_error !== null && recItem?.ghost_error !== undefined
              ? recItem.ghost_error.toFixed(4)
              : 'Pending reconnect'}
          </strong>
        </div>
        <div className="flex items-center justify-between text-[11px]">
          <span className="text-[#5B6B75]">Recovery Latency (HEALTHY)</span>
          <strong data-testid="recovery-latency-readout" className="text-[#0A5C5B]">
            {phase === 'healthy' &&
            recItem?.latency_ms !== null &&
            recItem?.latency_ms !== undefined
              ? `${recItem.latency_ms.toFixed(1)} ms`
              : 'Pending HEALTHY'}
          </strong>
        </div>
      </div>
    </section>
  )
}
