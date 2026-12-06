import { useState } from 'react'
import { InfoIcon } from '../Icons'

export function HowToReadPanel() {
  const [open, setOpen] = useState(false)

  return (
    <section
      aria-label="How to read this dashboard"
      data-testid="how-to-read-panel"
      className="tarang-card px-4 py-3 bg-[#F8FAFC] border-[#E6E9EC]"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs text-[#0F1B22]">
          <InfoIcon className="w-4 h-4 text-[#0E7C7B] shrink-0" />
          <span className="font-semibold">How to read this console:</span>
          <span className="text-[#475569]">
            Solid lines = <strong>OBSERVED</strong> sensor telemetry; dashed amber + shaded band ={' '}
            <strong>INFERRED</strong> 90% conformal history hold (<code className="font-mono">observed=false</code>).
          </span>
        </div>
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((v) => !v)}
          className="px-2.5 py-1 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F1F5F9] text-[11px] font-mono font-semibold text-[#0F1B22]"
        >
          {open ? 'Hide Guide' : 'Read Details'}
        </button>
      </div>

      {open && (
        <div className="mt-3 pt-3 border-t border-[#E6E9EC] grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3 text-xs text-[#334155]">
          <div className="rounded-lg bg-white border border-[#E6E9EC] p-2.5 space-y-1">
            <div className="font-mono font-bold text-[#0A5C5B]">1. Observed vs Inferred</div>
            <p>
              Physical sensors draw solid tracks (OBSERVED). Failed channels switch to temporary
              running-mean history estimates with 90% conformal bands (INFERRED, dashed), never shown as raw observed waveforms.
            </p>
          </div>
          <div className="rounded-lg bg-white border border-[#E6E9EC] p-2.5 space-y-1">
            <div className="font-mono font-bold text-[#0A5C5B]">2. Sensor-Health Abstention</div>
            <p>
              If fewer than 2 physical sensors pass Signal DNA health checks (&gt;= 0.55), TARANG abstains intentionally instead of guessing across blind channels.
            </p>
          </div>
          <div className="rounded-lg bg-white border border-[#E6E9EC] p-2.5 space-y-1">
            <div className="font-mono font-bold text-[#9A3412]">3. Near-Uniform Confidence Caveat</div>
            <p>
              Live API runs availability-only replay; DEV classifier calibration sits near uniform random null (E1 ECE 0.0777 vs 0.0517 null). Confidence never ranks errors.
            </p>
          </div>
          <div className="rounded-lg bg-white border border-[#E6E9EC] p-2.5 space-y-1">
            <div className="font-mono font-bold text-[#0A5C5B]">4. Recovery Reveal</div>
            <p>
              Reconnecting validates 5 clean windows (Probation) before restoring weights and logs estimated vs observed error against the 90% conformal band.
            </p>
          </div>
        </div>
      )}
    </section>
  )
}
