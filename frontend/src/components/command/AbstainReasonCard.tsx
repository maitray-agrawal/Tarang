import type { ModalityStatus, TrustEnvelope } from '../../api/types'
import { isAvailabilityOnlyModel, isPhysicalModality, MODALITY_META } from '../../utils/modalityMeta'
import { AlertIcon, DiamondIcon, ShieldIcon } from '../Icons'
import { TermTooltip } from '../TermTooltip'

export interface RiskCoverageContextSummary {
  experimentId: string
  coverage: number
  selectiveRisk: number
}

export interface AbstainReasonCardProps {
  trust: TrustEnvelope
  modalities: ModalityStatus[]
  riskCoverageContext?: RiskCoverageContextSummary | null
  onInspect: () => void
}

interface AbstainReasonRow {
  id: string
  icon: 'shield' | 'alert' | 'diamond'
  title: string
  detail: string
}

export function AbstainReasonCard({
  trust,
  modalities,
  riskCoverageContext,
  onInspect,
}: AbstainReasonCardProps) {
  const availabilityOnly = isAvailabilityOnlyModel(trust.model_version)
  if (!trust.abstained && !availabilityOnly) return null

  const reasons: AbstainReasonRow[] = []

  if (availabilityOnly) {
    reasons.push({
      id: 'model-uncalibrated',
      icon: 'shield',
      title: 'Calibrated fusion model not active',
      detail:
        'Current model (tarang-dataset-availability-only) monitors sensor health only and withholds machine-state classes intentionally.',
    })
  }

  const impaired = modalities.filter(
    (m) =>
      isPhysicalModality(m.modality) &&
      (m.availability === 'missing' || m.availability === 'degraded' || m.recovery_phase === 'failed'),
  )

  if (!availabilityOnly && trust.confidence < 0.65) {
    reasons.push({
      id: 'low-confidence',
      icon: 'alert',
      title: 'Low calibrated confidence',
      detail: `Calibrated max class probability is ${(trust.confidence * 100).toFixed(1)}%, below safe autonomous assertion threshold.`,
    })
  }

  if (trust.uncertainty >= 0.5) {
    reasons.push({
      id: 'high-uncertainty',
      icon: 'shield',
      title: 'High ensemble uncertainty',
      detail: `Normalized predictive entropy is ${trust.uncertainty.toFixed(2)} (gate <= 0.50), indicating high disagreement or ambiguity.`,
    })
  }

  if (trust.abstain_reason) {
    reasons.push({
      id: 'backend-reason',
      icon: 'shield',
      title: 'Gate decision log',
      detail: trust.abstain_reason,
    })
  }

  for (const mod of impaired) {
    const meta = MODALITY_META[mod.modality]
    reasons.push({
      id: `mod-${mod.modality}`,
      icon: mod.provenance === 'inferred' ? 'diamond' : 'alert',
      title: `${meta.shortLabel} sensor ${mod.availability}`,
      detail: `Fault: ${mod.failure_type} · Signal DNA health ${mod.reliability.toFixed(2)} · Phase ${mod.recovery_phase}.`,
    })
  }

  return (
    <section
      role="alert"
      aria-label="Insufficient evidence, here is why"
      data-testid="abstain-reason-card"
      className="rounded-xl border-2 border-slate-700 bg-abstained-hatch text-white p-4 space-y-3"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-white/15 border border-white/20 flex items-center justify-center shrink-0">
            <ShieldIcon className="w-4 h-4 text-[#98F2F0]" />
          </div>
          <div>
            <div className="text-[11px] font-mono font-bold uppercase tracking-wider text-[#FCA5A5] mb-0.5">
              {availabilityOnly
                ? 'ABSTAINED — Insufficient evidence: no calibrated model yet'
                : 'ABSTAINED — Insufficient Evidence'}
            </div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-bold text-white">
                Insufficient evidence, here is why
              </h2>
              <TermTooltip term="abstain" light />
            </div>
            <p className="text-xs text-slate-200 mt-0.5">
              Abstention is intentional safety protection — abstention is driven by sensor health when fewer than two physical modalities remain reliable.
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={onInspect}
          className="px-3 py-1.5 rounded-lg bg-white text-[#0B2A33] text-xs font-semibold hover:bg-slate-100 shrink-0"
        >
          Inspect Decision Boundary
        </button>
      </div>

      <ul className="grid grid-cols-1 md:grid-cols-2 gap-2 md:auto-rows-[minmax(69px,auto)]">
        {reasons.map((reason) => (
          <li
            key={reason.id}
            className="rounded-lg bg-slate-900/75 border border-white/15 px-3 py-2 flex items-start gap-2 md:min-h-[69px]"
          >
            {reason.icon === 'diamond' ? (
              <DiamondIcon className="w-3.5 h-3.5 text-[#FDBA74] mt-0.5 shrink-0" />
            ) : reason.icon === 'alert' ? (
              <AlertIcon className="w-3.5 h-3.5 text-[#FCA5A5] mt-0.5 shrink-0" />
            ) : (
              <ShieldIcon className="w-3.5 h-3.5 text-[#98F2F0] mt-0.5 shrink-0" />
            )}
            <div className="min-w-0">
              <div className="text-xs font-semibold text-white">{reason.title}</div>
              <p className="text-[11px] font-mono text-slate-200 mt-0.5 break-words">
                {reason.detail}
              </p>
            </div>
          </li>
        ))}
      </ul>

      <div className="rounded-lg bg-slate-950/65 border border-white/10 px-3 py-2 text-[11px] font-mono text-slate-200 flex flex-wrap items-center justify-between gap-2">
        <span>
          <strong className="text-[#98F2F0]">Risk-Coverage Context:</strong>{' '}
          {riskCoverageContext
            ? `Stored ${riskCoverageContext.experimentId} artifact reports selective risk ${riskCoverageContext.selectiveRisk.toFixed(3)} at ${(riskCoverageContext.coverage * 100).toFixed(1)}% coverage.`
            : 'No risk-coverage benchmark artifact returned by /api/experiments yet (metrics remain unfabricated until computed).'}
        </span>
      </div>
    </section>
  )
}
