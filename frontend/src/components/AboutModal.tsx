import { CloseIcon, ShieldIcon } from './Icons'
import { TermTooltip } from './TermTooltip'

export interface AboutModalProps {
  open: boolean
  onClose: () => void
}

/**
 * Honest Scope & Claims dialog grounded strictly in `.brain/SUMMARY.md > Decisions`.
 * Contains zero hard-coded evaluation numbers or overstated accuracy claims.
 */
export function AboutModal({ open, onClose }: AboutModalProps) {
  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 bg-[#0B2A33]/40 backdrop-blur-[1px]"
        onClick={onClose}
        aria-hidden="true"
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="About TARANG Claims and Scope"
        className="relative z-10 w-full max-w-xl max-h-[85vh] overflow-y-auto rounded-xl bg-white border border-[#E6E9EC] shadow-2xl p-6 space-y-4 text-xs text-[#0F1B22]"
      >
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-[#D7F2EA] text-[#0E7C7B] flex items-center justify-center">
              <ShieldIcon className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-[#0F1B22]">
                About TARANG — Honest Claims &amp; Scope
              </h2>
              <p className="text-[11px] text-[#475569]">
                When Sensors Fail, Intelligence Continues · SNH&apos;26 SenseFusion
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close about dialog"
            className="w-8 h-8 rounded-lg border border-[#E6E9EC] hover:bg-[#F8FAFC] flex items-center justify-center text-[#475569]"
          >
            <CloseIcon className="w-4 h-4" />
          </button>
        </div>

        <section className="rounded-lg bg-[#F0FDFA] border border-[#0E7C7B]/30 p-3.5 space-y-1.5">
          <h3 className="font-bold text-[#0A5C5B] uppercase font-mono text-[11px]">
            What TARANG Claims &amp; Demonstrates
          </h3>
          <ul className="list-disc pl-4 space-y-1 text-[#0F1B22]">
            <li>Calibrated Signal DNA sensor-health detection on injected faults with measured false-alarm rate and recall.</li>
            <li>Leakage-safe run-level cross-validation protocol (<code className="font-mono">run_id</code> / fold-isolated preprocessing) paired with honest random and majority nulls.</li>
            <li>Selective prediction and intentional abstention as measured (risk-coverage trade-offs vs uniform random abstention under sensor-health rule (a)).</li>
            <li>Sensor reconnection recovery handshake (<code className="font-mono">FAILED → PROBATION → RESTORING → HEALTHY</code>) with rollback protection and measured transition latency.</li>
            <li>Reliability-conditioned gating where Signal DNA drives a noisy acoustic or impaired modality&apos;s fusion weight toward zero.</li>
          </ul>
        </section>

        <section className="rounded-lg bg-[#FFF7ED] border border-[#F5921E]/40 p-3.5 space-y-1.5">
          <h3 className="font-bold text-[#9A3412] uppercase font-mono text-[11px]">
            Honest Limitations &amp; Prohibitions
          </h3>
          <ul className="list-disc pl-4 space-y-1 text-[#0F1B22]">
            <li>
              Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health.{' '}
              <TermTooltip term="calibrationCaveat" ariaLabel="Near-Uniform Calibration Caveat tooltip" />{' '}
              <span className="font-mono text-[10px] text-[#9A3412]">(calibrated, near-uniform in this dataset)</span>
            </li>
            <li>TARANG does not claim accurate multiclass machine-state classification, better calibration than baselines, or higher accuracy over <code className="font-mono">B4</code>: classification stays near chance on 9 development runs, while the 2 outer test runs (<code className="font-mono">dataset4</code>, <code className="font-mono">dataset5</code>) remain sealed.</li>
            <li>Removing vibration improves some runs strictly because of cross-run vibration domain shift — never cited as evidence of universal fault resilience.</li>
            <li>Runtime abstention enforces sensor-health sufficiency rule (a); neither calibrated confidence nor Mahalanobis OOD distance alone separated errors with a run-cluster 95% CI above chance.</li>
            <li>Learned cross-modal Ghost estimators lost to simple within-run history on DEV runs; runtime ships <code className="font-mono">running_mean_history</code> with 90% split-conformal bands for short gaps (worst held-out run coverage <code className="font-mono">0.70</code> on vibration, <code className="font-mono">dataset16</code>), always labelled <code className="font-mono">INFERRED</code> (<code className="font-mono">observed=false</code>) and never reconstructs raw waveforms.</li>
            <li>Interactive faults are precomputed scenarios generated by the real fault injector; any disconnected fallback is explicitly labelled <code className="font-mono">Recorded demo session (offline)</code> and never presented as live telemetry.</li>
          </ul>
        </section>
      </div>
    </div>
  )
}
