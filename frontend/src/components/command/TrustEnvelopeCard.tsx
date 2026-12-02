import type { TrustEnvelope } from '../../api/types'
import {
  formatMachineState,
  getUncertaintyBand,
  isAvailabilityOnlyModel,
} from '../../utils/modalityMeta'
import { CheckCircleIcon, DiamondIcon, InfoIcon, ShieldIcon } from '../Icons'
import { StatusChip, type UiVariant } from '../StatusChip'

export interface TrustEnvelopeCardProps {
  trust: TrustEnvelope | null
  onInspect: () => void
  variant?: UiVariant
  errorMessage?: string | null
}

export function TrustEnvelopeCard({
  trust,
  onInspect,
  variant,
  errorMessage,
}: TrustEnvelopeCardProps) {
  const effectiveVariant: UiVariant =
    variant ??
    (!trust
      ? 'empty'
      : trust.abstained
        ? 'abstained'
        : trust.inferred_count > 0
          ? 'degraded'
          : 'healthy')

  if (effectiveVariant === 'loading') {
    return (
      <section
        aria-label="Trust Envelope"
        data-variant="loading"
        className="tarang-card p-5 h-64 animate-pulse bg-white/80 space-y-3"
      >
        <div className="h-4 w-36 rounded bg-[#E6E9EC]" />
        <div className="h-10 rounded bg-[#F1F5F9]" />
        <div className="h-20 rounded bg-[#F8FAFC]" />
      </section>
    )
  }

  if (effectiveVariant === 'error') {
    return (
      <section
        aria-label="Trust Envelope"
        data-variant="error"
        className="tarang-card p-5 border-[#D64545]/45 bg-[#FEF2F2]/60 space-y-2"
      >
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#991B1B]">Trust Envelope</h3>
          <StatusChip variant="error" />
        </div>
        <p className="text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Unable to load TrustEnvelope calibration data.'}
        </p>
      </section>
    )
  }

  if (effectiveVariant === 'empty' || !trust) {
    return (
      <section
        aria-label="Trust Envelope"
        data-variant="empty"
        className="tarang-card p-5 bg-[#F8FAFC] space-y-2"
      >
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#0F1B22]">Trust Envelope</h3>
          <StatusChip variant="empty" />
        </div>
        <p className="text-xs font-mono text-[#5B6B75]">
          No calibrated prediction envelope emitted yet.
        </p>
      </section>
    )
  }

  const uncertaintyBand = getUncertaintyBand(trust.uncertainty)
  const availabilityOnly = isAvailabilityOnlyModel(trust.model_version)

  return (
    <section
      data-variant={effectiveVariant}
      className={`tarang-card p-5 space-y-4 ${
        trust.abstained
          ? 'border-slate-700'
          : effectiveVariant === 'recovering'
            ? 'border-[#0E7C7B]'
            : ''
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-[#D7F2EA] text-[#0E7C7B] flex items-center justify-center">
            <ShieldIcon className="w-4 h-4" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-bold text-[#0F1B22]">Trust Envelope</h3>
              <StatusChip variant={effectiveVariant} />
            </div>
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

      <div className="rounded-xl bg-[#F8FAFC] border border-[#E6E9EC] p-3 flex items-center justify-between gap-2">
        <span className="text-xs text-[#5B6B75] font-medium shrink-0">Primary Prediction</span>
        <span
          className={`px-2.5 py-1 rounded-md text-xs font-mono font-bold text-right ${
            trust.abstained || availabilityOnly
              ? 'bg-abstained-hatch text-white'
              : 'bg-[#D7F2EA] text-[#0E7C7B]'
          }`}
        >
          {formatMachineState(trust.state, trust.abstained, trust.model_version)}
        </span>
      </div>

      {/* Confidence and Ensemble Uncertainty rendered as strictly separate quantities with tooltips */}
      <div className="grid grid-cols-2 gap-3 text-xs font-mono">
        <div className="rounded-xl border border-[#E6E9EC] p-3">
          <div className="flex items-center justify-between text-[10px] text-[#5B6B75] uppercase">
            <span>Calibrated Conf.</span>
            <span
              title="Calibrated max class probability after temperature scaling (separate from ensemble uncertainty)."
              aria-label="Calibrated Confidence tooltip"
              className="cursor-help"
            >
              <InfoIcon className="w-3 h-3" />
            </span>
          </div>
          <div className="text-lg font-bold text-[#0F1B22] mt-0.5">
            {availabilityOnly ? '—' : `${(trust.confidence * 100).toFixed(1)}%`}
          </div>
          <div className="text-[10px] text-[#5B6B75]">
            {availabilityOnly ? 'No calibrated model yet' : 'Max class probability'}
          </div>
        </div>

        <div className="rounded-xl border border-[#E6E9EC] p-3">
          <div className="flex items-center justify-between text-[10px] text-[#5B6B75] uppercase">
            <span>Uncertainty</span>
            <span
              title="Normalized ensemble predictive entropy (0.00-1.00), independent of confidence."
              aria-label="Ensemble Uncertainty tooltip"
              className="cursor-help"
            >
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
          {trust.inferred_count > 0 ? ' (Ghost Channel)' : ''}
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
