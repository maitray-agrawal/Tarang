import { CloseIcon, ShieldIcon } from './Icons'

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
            <li>Calibrated Signal DNA sensor-health detection on injected faults with measured false-alarm and recall.</li>
            <li>Leakage-safe run-level cross-validation protocol (`run_id` / fold-isolated preprocessing) paired with honest random nulls.</li>
            <li>Selective prediction and intentional abstention behavior as measured (risk-coverage trade-offs vs random abstention).</li>
            <li>Sensor reconnection recovery handshake (Failed → Probation → Restoring → Healthy) as measured.</li>
            <li>Reliability-conditioned gating where Signal DNA reduces a faulty modality&apos;s fusion weight toward zero.</li>
          </ul>
        </section>

        <section className="rounded-lg bg-[#FFF7ED] border border-[#F5921E]/40 p-3.5 space-y-1.5">
          <h3 className="font-bold text-[#9A3412] uppercase font-mono text-[11px]">
            Honest Limitations &amp; Prohibitions
          </h3>
          <ul className="list-disc pl-4 space-y-1 text-[#0F1B22]">
            <li>TARANG does not claim accurate multiclass machine-state classification or overall superiority over B4 on the CNC milling subset.</li>
            <li>Removing vibration improves some runs strictly because of cross-run vibration domain shift — never presented as universal fault resilience.</li>
            <li>Ghost Channel cross-modal imputation does not beat a healthy mean-embedding baseline across modalities and is not used to fabricate predictions.</li>
            <li>Interactive demo faults represent precomputed or seeded scenarios from the real fault injector replayed safely over derived data.</li>
          </ul>
        </section>
      </div>
    </div>
  )
}
