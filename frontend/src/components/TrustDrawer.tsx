import { useEffect } from 'react'
import { useTarang } from '../context/TarangContext'
import {
  formatMachineState,
  getUncertaintyBand,
  isAvailabilityOnlyModel,
  isPhysicalModality,
  MODALITY_META,
} from '../utils/modalityMeta'
import { CheckCircleIcon, CloseIcon, DiamondIcon, DownloadIcon, InfoIcon, ShieldIcon } from './Icons'
import { TermTooltip } from './TermTooltip'

export function TrustDrawer() {
  const { isDrawerOpen, closeDrawer, currentFrame } = useTarang()

  useEffect(() => {
    if (!isDrawerOpen) return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') closeDrawer()
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [closeDrawer, isDrawerOpen])

  if (!isDrawerOpen) return null

  const trust = currentFrame?.trust
  const modalities = currentFrame?.modalities ?? []
  const availabilityOnly = isAvailabilityOnlyModel(trust?.model_version)
  const uncertaintyBand = trust
    ? getUncertaintyBand(trust.uncertainty)
    : { label: '—', toneClass: 'bg-[#F1F5F9] text-[#5B6B75]' }

  const handleExport = () => {
    if (!trust || !currentFrame) return
    const payload = {
      window_id: currentFrame.window_id,
      run_id: currentFrame.run_id,
      ts: currentFrame.ts,
      trust,
      modalities,
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `trust-envelope-${currentFrame.window_id}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="fixed inset-0 z-40">
      <div
        className="fixed inset-0 bg-[#0B2A33]/30 backdrop-blur-[1px]"
        onClick={closeDrawer}
        aria-hidden="true"
      />
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Trust Envelope Drawer"
        className="fixed inset-y-0 right-0 z-50 w-[480px] max-w-full h-screen bg-white border-l border-[#E6E9EC] shadow-2xl flex flex-col"
      >
        {/* Sticky Drawer Header */}
        <div className="p-5 border-b border-[#E6E9EC] bg-white shrink-0">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-[#D7F2EA] flex items-center justify-center text-[#0E7C7B]">
                <ShieldIcon className="w-4 h-4" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-bold text-[#0F172A] tracking-tight">
                    Trust Envelope
                  </h2>
                  <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-medium bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40">
                    {trust?.data_origin === 'live' ? 'Live Audit' : 'Replay Audit'}
                  </span>
                </div>
                <p className="text-[11px] text-[#5B6B75]">
                  Epistemic uncertainty &amp; calibrated decision boundary
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={closeDrawer}
              aria-label="Close Trust Envelope Drawer"
              className="w-8 h-8 rounded-lg border border-[#E6E9EC] hover:bg-[#F8FAFC] flex items-center justify-center text-[#5B6B75] hover:text-[#0F1B22]"
            >
              <CloseIcon className="w-4 h-4" />
            </button>
          </div>

          <div className="mt-3.5 px-3 py-1.5 rounded-md bg-[#F6F7F8] border border-[#E6E9EC] flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#5B6B75]">
            <span>
              Window:{' '}
              <strong className="text-[#0F1B22]">
                {currentFrame?.window_id ?? 'unavailable'}
              </strong>
            </span>
            <span>•</span>
            <span>
              Model:{' '}
              <strong className="text-[#0F1B22]">
                {trust?.model_version ?? '—'}
              </strong>
            </span>
            <span>•</span>
            <span>
              Origin:{' '}
              <strong className="px-1.5 py-0.5 rounded bg-[#FFF7ED] text-[#B45309]">
                {trust?.data_origin === 'live' ? 'Live' : 'Replay'}
              </strong>
            </span>
          </div>
        </div>

        {/* Independently Scrollable Body */}
        <div
          data-testid="trust-drawer-scroll-body"
          className="flex-1 overflow-y-auto p-5 space-y-5"
        >
          {!trust || !currentFrame ? (
            <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-5 text-center text-xs text-[#5B6B75]">
              No active telemetry window available to inspect.
            </div>
          ) : (
            <>
              {/* 1. Predicted Machine State */}
              <section className="bg-[#F8FAFC] border border-[#E6E9EC] rounded-xl p-3.5">
                <div className="text-[10px] font-mono uppercase tracking-wider text-[#5B6B75] mb-1.5 font-medium">
                  Predicted Machine State
                </div>
                <div className="flex items-center justify-between gap-2">
                  <div
                    className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm font-semibold ${
                      trust.abstained || availabilityOnly
                        ? 'bg-abstained-hatch text-white border border-slate-700'
                        : trust.state === 'normal'
                          ? 'bg-[#D7F2EA] text-[#0E7C7B] border border-[#0E7C7B]/30'
                          : trust.state === 'abnormal'
                            ? 'bg-[#FFF7ED] text-[#B45309] border border-[#F5921E]/40'
                            : 'bg-[#FEF2F2] text-[#D64545] border border-[#D64545]/40'
                    }`}
                  >
                    {formatMachineState(trust.state, trust.abstained, trust.model_version)}
                  </div>
                  <span className="text-[11px] font-mono text-[#5B6B75] text-right">
                    3-class CNC operating state
                  </span>
                </div>
              </section>

              {/* 2. Class Probabilities */}
              <section className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold text-[#0F172A] uppercase font-mono">
                    Class Probabilities
                  </h3>
                  <span className="text-[10px] font-mono text-[#5B6B75]">
                    Calibrated posterior (near-uniform in this dataset)
                  </span>
                </div>
                {availabilityOnly ? (
                  <div className="bg-[#F8FAFC] border border-[#E6E9EC] rounded-xl p-3.5 text-xs font-mono text-[#5B6B75]">
                    Insufficient evidence: no calibrated model yet — class prediction probabilities are withheld.
                  </div>
                ) : (
                  <div className="bg-white border border-[#E6E9EC] rounded-xl p-3.5 space-y-3 font-mono text-xs">
                    {(['normal', 'abnormal', 'defective_tool'] as const).map((clsKey) => {
                      const p = trust.probs[clsKey] ?? 0
                      const pct = (p * 100).toFixed(1)
                      const barColor =
                        clsKey === 'normal'
                          ? '#0E7C7B'
                          : clsKey === 'abnormal'
                            ? '#F5921E'
                            : '#D64545'
                      return (
                        <div key={clsKey}>
                          <div className="flex items-center justify-between mb-1">
                            <span className="font-medium text-[#0F1B22] flex items-center gap-1.5">
                              <span
                                className="w-2 h-2 rounded-full"
                                style={{ backgroundColor: barColor }}
                              />
                              {clsKey}
                            </span>
                            <span className="font-semibold text-[#0F1B22]">
                              {pct}%{' '}
                              <span className="text-[#5B6B75] font-normal">
                                ({p.toFixed(3)})
                              </span>
                            </span>
                          </div>
                          <div className="w-full h-2 bg-[#F1F5F9] rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all"
                              style={{
                                width: `${Math.min(100, Math.max(0, p * 100))}%`,
                                backgroundColor: barColor,
                              }}
                            />
                          </div>
                        </div>
                      )
                    })}
                  </div>
                )}
              </section>

              {/* 3. Separate Calibrated Confidence vs Ensemble Uncertainty */}
              <section className="space-y-2">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold text-[#0F172A] uppercase font-mono">
                    Confidence vs Uncertainty
                  </h3>
                  <span className="text-[10px] font-mono text-[#5B6B75]">
                    Independent metrics (do not sum to 100%)
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="bg-white border border-[#E6E9EC] rounded-xl p-3 flex flex-col justify-between">
                    <div>
                      <div className="text-[11px] font-mono text-[#5B6B75] font-medium mb-1 flex items-center justify-between gap-1">
                        <span>Calibrated Confidence</span>
                        <TermTooltip term="confidence" ariaLabel="Calibrated Confidence tooltip" />
                      </div>
                      <div className="text-2xl font-bold font-mono text-[#0F1B22]">
                        {availabilityOnly ? '—' : `${(trust.confidence * 100).toFixed(1)}%`}
                        <span className="text-xs font-normal text-[#5B6B75] block mt-0.5">
                          {availabilityOnly ? 'No calibrated model yet' : `(${trust.confidence.toFixed(3)})`}
                        </span>
                      </div>
                    </div>
                    <p className="mt-3 pt-2 border-t border-[#E6E9EC] text-[10px] leading-tight text-[#5B6B75]">
                      calibrated, near-uniform in this dataset
                    </p>
                  </div>

                  <div className="bg-white border border-[#E6E9EC] rounded-xl p-3 flex flex-col justify-between">
                    <div>
                      <div className="flex items-center justify-between text-[11px] font-mono text-[#5B6B75] font-medium mb-1">
                        <span>Ensemble Uncertainty</span>
                        <span
                          title="Normalized ensemble predictive entropy across members (0.00-1.00)."
                          className="text-[#5B6B75]"
                        >
                          <InfoIcon className="w-3.5 h-3.5" />
                        </span>
                      </div>
                      <div className="text-2xl font-bold font-mono text-[#0F1B22]">
                        {trust.uncertainty.toFixed(2)}
                        <span
                          className={`inline-block mt-1 px-2 py-0.5 rounded text-[10px] font-medium ${uncertaintyBand.toneClass}`}
                        >
                          {uncertaintyBand.label}
                        </span>
                      </div>
                    </div>
                    <p className="mt-3 pt-2 border-t border-[#E6E9EC] text-[10px] leading-tight text-[#5B6B75]">
                      Normalized predictive entropy (0–1) across ensemble heads.
                    </p>
                  </div>
                </div>
                <div className="rounded-lg bg-[#FFF7ED] border border-[#F5921E]/40 px-3 py-2 flex items-start gap-2 text-[11px] text-[#9A3412]">
                  <span className="leading-snug">
                    Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health.
                  </span>
                  <TermTooltip
                    term="calibrationCaveat"
                    ariaLabel="Near-Uniform Calibration Caveat tooltip"
                    className="shrink-0 mt-0.5"
                  />
                </div>
              </section>

              {/* 4. Abstain Decision & Explicit Reason */}
              <section
                className={`rounded-xl p-3.5 border space-y-1.5 ${
                  trust.abstained
                    ? 'bg-abstained-hatch text-white border-slate-700'
                    : 'bg-[#D7F2EA]/40 text-[#0B2A33] border-[#0E7C7B]/30'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold font-mono">
                    Abstain Decision: {trust.abstained ? 'ABSTAINED (true)' : 'Not Abstained (false)'}
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-mono font-semibold ${
                      trust.abstained
                        ? 'bg-[#D64545] text-white'
                        : 'bg-white text-[#0E7C7B] border border-[#0E7C7B]/20'
                    }`}
                  >
                    {trust.abstained ? 'HUMAN REVIEW' : 'AUTONOMY ACTIVE'}
                  </span>
                </div>
                <p
                  className={`text-[11px] font-mono leading-relaxed ${
                    trust.abstained ? 'text-slate-200' : 'text-[#0F1B22]'
                  }`}
                >
                  {trust.abstained
                    ? trust.abstain_reason ?? 'Epistemic uncertainty exceeded safe abstention threshold.'
                    : `Confidence ${(trust.confidence * 100).toFixed(1)}% & uncertainty ${trust.uncertainty.toFixed(2)} satisfy safe operating gates.`}
                </p>
              </section>

              {/* 5. Modality Evidence & Fusion Weights */}
              <section className="space-y-2.5">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-semibold text-[#0F172A] uppercase font-mono">
                    Modality Evidence &amp; Fusion Weights
                  </h3>
                  <span className="text-[10px] font-mono text-[#5B6B75]">
                    {trust.observed_count} Observed · {trust.inferred_count} Inferred
                  </span>
                </div>

                {/* Stacked Bar over physical modalities */}
                <div className="w-full h-3 bg-[#F1F5F9] rounded-md overflow-hidden flex">
                  {modalities
                    .filter((m) => isPhysicalModality(m.modality) && m.weight > 0)
                    .map((m) => {
                      const meta = MODALITY_META[m.modality]
                      const color = m.provenance === 'inferred' ? '#F5921E' : meta.color
                      return (
                        <div
                          key={m.modality}
                          style={{
                            width: `${(m.weight * 100).toFixed(1)}%`,
                            backgroundColor: color,
                          }}
                          title={`${meta.shortLabel}: ${(m.weight * 100).toFixed(0)}%`}
                        />
                      )
                    })}
                </div>

                <div className="space-y-2 font-mono text-xs">
                  {modalities.map((m) => {
                    const meta = MODALITY_META[m.modality]
                    const physical = isPhysicalModality(m.modality)
                    const inferred = m.provenance === 'inferred'
                    return (
                      <div
                        key={m.modality}
                        className={`p-2.5 rounded-xl flex items-center justify-between border ${
                          !physical
                            ? 'bg-[#F8FAFC] border-dashed border-[#7A8791]/50'
                            : inferred
                              ? 'bg-[#FFF7ED] border-[#F5921E]/40'
                              : 'bg-white border-[#E6E9EC]'
                        }`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <div
                            className={`w-6 h-6 rounded-full flex items-center justify-center shrink-0 ${
                              !physical
                                ? 'bg-[#E2E8F0] text-[#475569]'
                                : inferred
                                  ? 'bg-[#FFEDD5] text-[#B45309]'
                                  : 'bg-[#D7F2EA] text-[#0E7C7B]'
                            }`}
                          >
                            {!physical ? (
                              <span className="text-[10px] font-bold">CTX</span>
                            ) : inferred ? (
                              <DiamondIcon className="w-3 h-3" />
                            ) : (
                              <CheckCircleIcon className="w-3.5 h-3.5" />
                            )}
                          </div>
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-bold text-[#0F1B22]">
                                {meta.shortLabel}
                              </span>
                              {!physical ? (
                                <span className="px-1.5 py-0.5 rounded bg-[#E2E8F0] text-[#475569] text-[10px]">
                                  Context (Not a physical sensor)
                                </span>
                              ) : inferred ? (
                                <span className="px-1.5 py-0.5 rounded bg-[#FFEDD5] text-[#B45309] border border-[#F5921E]/40 text-[10px]">
                                  Inferred (Ghost Channel)
                                </span>
                              ) : (
                                <span className="px-1.5 py-0.5 rounded bg-[#D7F2EA] text-[#0E7C7B] text-[10px]">
                                  Observed
                                </span>
                              )}
                            </div>
                            <div
                              className="text-[11px] text-[#5B6B75] truncate"
                              title={
                                physical
                                  ? 'Health score from the Signal DNA fault detector (0.00-1.00), not the probability that the machine state prediction is correct.'
                                  : undefined
                              }
                            >
                              {physical
                                ? `Sensor health ${m.reliability.toFixed(2)} · Phase: ${m.recovery_phase}`
                                : 'Feedrate, spindle speed, tool metadata'}
                            </div>
                          </div>
                        </div>

                        <div className="text-right shrink-0 ml-2">
                          <div className="font-bold text-[#0F1B22]">
                            {(m.weight * 100).toFixed(0)}%{' '}
                            <span className="text-[10px] font-normal text-[#5B6B75]">
                              Weight
                            </span>
                          </div>
                          <div className="text-[10px] text-[#5B6B75]">
                            {!physical
                              ? '(Context only)'
                              : inferred
                                ? '(Down-weighted)'
                                : `(${m.availability})`}
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              </section>
            </>
          )}
        </div>

        {/* Sticky Drawer Footer */}
        <div className="p-4 border-t border-[#E6E9EC] bg-[#F8FAFC] shrink-0 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#5B6B75]">
            <span className="px-2 py-0.5 rounded bg-white border border-[#E6E9EC]">
              Window: <strong className="text-[#0F1B22]">{currentFrame?.window_id ?? '—'}</strong>
            </span>
            <span className="px-2 py-0.5 rounded bg-white border border-[#E6E9EC]">
              Model: <strong className="text-[#0F1B22]">{trust?.model_version ?? '—'}</strong>
            </span>
            <button
              type="button"
              onClick={handleExport}
              disabled={!trust}
              className="px-2.5 py-1 rounded bg-[#0E7C7B] disabled:opacity-50 text-white text-[10px] font-semibold hover:bg-[#0A5C5B] inline-flex items-center gap-1"
            >
              <DownloadIcon className="w-3 h-3" />
              <span>Export Envelope</span>
            </button>
          </div>
          <p className="text-[10px] text-[#5B6B75] font-mono text-center">
            Audit telemetry bound to replay frame &amp; frozen v1 TrustEnvelope contract.
          </p>
        </div>
      </aside>
    </div>
  )
}
