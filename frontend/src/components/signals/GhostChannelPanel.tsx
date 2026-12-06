import type { GhostStatus, ModalityStatus, RecoveryStatusItem } from '../../api/types'
import { isPhysicalModality, MODALITY_META } from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon } from '../Icons'

export interface GhostChannelPanelProps {
  modalities: ModalityStatus[]
  ghost: GhostStatus | null
  recovery: RecoveryStatusItem[]
}

export function GhostChannelPanel({
  modalities,
  ghost,
  recovery,
}: GhostChannelPanelProps) {
  const physical = modalities.filter((m) => isPhysicalModality(m.modality))
  const observed = physical.filter((m) => m.provenance === 'observed')
  const inferred = physical.filter((m) => m.provenance === 'inferred')
  const ghostRec = recovery.find((r) => r.ghost_error !== null)

  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-[#0F1B22]">Ghost Channel</h3>
          <p className="text-xs text-[#5B6B75]">
            Ghost v2 temporary running-mean history hold &amp; 90% split-conformal bounds (observed=false)
          </p>
        </div>
        {ghost?.inferred || inferred.length > 0 ? (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40 font-mono text-[10px] font-semibold">
            <DiamondIcon className="w-3 h-3" />
            INFERRED
          </span>
        ) : (
          <span className="px-2 py-0.5 rounded-full bg-[#F1F5F9] text-[#5B6B75] font-mono text-[10px] font-semibold">
            IDLE
          </span>
        )}
      </div>

      {/* Side-by-side Observed vs Inferred */}
      <div className="grid grid-cols-2 gap-3 text-xs">
        <div className="rounded-xl border border-[#0E7C7B]/30 bg-[#F0FDFA] p-3 space-y-1.5">
          <div className="flex items-center gap-1.5 font-mono font-bold text-[#0E7C7B]">
            <CheckCircleIcon className="w-3.5 h-3.5" />
            <span>Observed ({observed.length})</span>
          </div>
          {observed.length === 0 ? (
            <div className="font-mono text-[11px] text-[#5B6B75]">None active</div>
          ) : (
            observed.map((m) => (
              <div key={m.modality} className="font-mono text-[11px] text-[#0F1B22] flex justify-between">
                <span>{MODALITY_META[m.modality].shortLabel}</span>
                <strong>{(m.weight * 100).toFixed(0)}%</strong>
              </div>
            ))
          )}
        </div>

        <div className="rounded-xl border border-[#F5921E]/40 bg-[#FFF7ED] p-3 space-y-1.5">
          <div className="flex items-center gap-1.5 font-mono font-bold text-[#B45309]">
            <DiamondIcon className="w-3 h-3" />
            <span>Inferred ({inferred.length})</span>
          </div>
          {inferred.length === 0 ? (
            <div className="font-mono text-[11px] text-[#5B6B75]">None synthesized</div>
          ) : (
            inferred.map((m) => (
              <div key={m.modality} className="font-mono text-[11px] text-[#7C2D12] flex justify-between">
                <span>{MODALITY_META[m.modality].shortLabel} ◇</span>
                <strong>{(m.weight * 100).toFixed(0)}%</strong>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-3 space-y-1 text-xs font-mono">
        <div className="flex justify-between">
          <span className="text-[#5B6B75]">Ghost 90% Conformal Band</span>
          <span className="font-bold text-[#0F1B22]">
            {ghost?.inferred && typeof ghost.summary_low === 'number' && typeof ghost.summary_high === 'number'
              ? `[${ghost.summary_low.toFixed(4)}, ${ghost.summary_high.toFixed(4)}]`
              : ghost
                ? `± ${ghost.uncertainty.toFixed(2)}`
                : 'N/A'}
          </span>
        </div>
        {ghost?.inferred && typeof ghost.summary_value === 'number' && (
          <div className="text-[11px] text-[#9A3412]">
            {ghost.summary_metric_name}: {ghost.summary_value.toFixed(4)} · gap {ghost.gap_length ?? 1} · {ghost.method ?? 'history_hold_conformal'}
          </div>
        )}
        <p className="text-[10px] text-[#5B6B75]">
          Estimates temporary window features (not raw waveforms); never flagged observed=true.
        </p>
      </div>

      {/* Probation Gate Error Slot */}
      <div className="rounded-xl border border-dashed border-[#7A8791]/60 bg-white p-3 space-y-1 text-xs font-mono">
        <div className="text-[10px] uppercase tracking-wider text-[#5B6B75] font-semibold">
          Probation Gate — Real-vs-Inferred Error
        </div>
        {ghostRec ? (
          <div className="text-sm font-bold text-[#0E7C7B]">
            {ghostRec.modality}: nRMSE {ghostRec.ghost_error?.toFixed(4)}
          </div>
        ) : (
          <div className="text-[11px] text-[#5B6B75]">
            Awaiting physical sensor restoration to measure real-vs-inferred discrepancy.
          </div>
        )}
      </div>
    </section>
  )
}
