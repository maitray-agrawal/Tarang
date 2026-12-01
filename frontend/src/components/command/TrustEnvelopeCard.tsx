import type { TrustEnvelope } from '../../api/types'
import { formatMachineState, getUncertaintyBand } from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon, InfoIcon, ShieldIcon } from '../Icons'

export interface TrustEnvelopeCardProps {
  trust: TrustEnvelope
  onInspect: () => void
}

export function TrustEnvelopeCard({ trust, onInspect }: TrustEnvelopeCardProps) {
  const uncertaintyBand = getUncertaintyBand(trust.uncertainty)

  return (
    <section className="tarang-card p-5 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-[#D7F2EA] text-[#0E7C7B] flex items-center justify-center">
            <ShieldIcon className="w-4 h-4" />
          </div>
          <div>
            <h3 className="text-sm font-bold text-[#0F1B22]">Trust Envelope</h3>
            <p className="text-xs text-[#5B6B75]">
              Epistemic uncertainty &amp; abstention shield
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onInspect}
          className="px-2.5 py-1.5 rounded-lg border border-[#0E7C7B]/30 bg-[#F0FDFA] hover:bg-[#D7F2EA] text-[#0E7C7B] text-xs font-semibold"
        >
          Inspect Envelope
        </button>
      </div>

      <div className="rounded-xl bg-[#F8FAFC] border border-[#E6E9EC] p-3 flex items-center justify-between">
        <span className="text-xs text-[#5B6B75] font-medium">Primary Prediction</span>
        <span
          className={`px-2.5 py-1 rounded-md text-xs font-mono font-bold ${
            trust.abstained
              ? 'bg-abstained-hatch text-white'
              : 'bg-[#D7F2EA] text-[#0E7C7B]'
          }`}
        >
          {formatMachineState(trust.state, trust.abstained)}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3 text-xs font-mono">
        <div className="rounded-xl border border-[#E6E9EC] p-3">
          <div className="text-[10px] text-[#5B6B75] uppercase">Calibrated Conf.</div>
          <div className="text-lg font-bold text-[#0F1B22] mt-0.5">
            {(trust.confidence * 100).toFixed(1)}%
          </div>
          <div className="text-[10px] text-[#5B6B75]">Max class probability</div>
        </div>

        <div className="rounded-xl border border-[#E6E9EC] p-3">
          <div className="flex items-center justify-between text-[10px] text-[#5B6B75] uppercase">
            <span>Uncertainty</span>
            <span title="Normalized ensemble predictive entropy (0.00-1.00)">
              <InfoIcon className="w-3 h-3" />
            </span>
          </div>
          <div className="text-lg font-bold text-[#0F1B22] mt-0.5">
            {trust.uncertainty.toFixed(2)}
          </div>
          <div className="text-[10px] text-[#5B6B75]">{uncertaintyBand.label}</div>
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
        <span className="inline-flex items-center gap-1 text-[#0E7C7B]">
          <CheckCircleIcon className="w-3.5 h-3.5" />
          {trust.observed_count} Observed
        </span>
        <span className="inline-flex items-center gap-1 text-[#B45309]">
          <DiamondIcon className="w-3 h-3" />
          {trust.inferred_count} Inferred
        </span>
      </div>

      <div
        className={`rounded-xl p-3 border text-xs font-mono ${
          trust.abstained
            ? 'bg-abstained-hatch text-white border-slate-700'
            : 'bg-[#D7F2EA]/35 text-[#0B2A33] border-[#0E7C7B]/25'
        }`}
      >
        <div className="font-bold">
          Abstention Status: {trust.abstained ? 'ABSTAINED' : 'No Abstention'}
        </div>
        <div className="text-[11px] mt-0.5 opacity-90">
          {trust.abstained
            ? trust.abstain_reason ?? 'Insufficient multi-modal evidence.'
            : 'Predictions within calibrated certainty & entropy bounds.'}
        </div>
      </div>
    </section>
  )
}
