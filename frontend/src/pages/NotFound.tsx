import { Link } from 'react-router-dom'
import { AlertIcon, GridIcon } from '../components/Icons'

const VALID_ROUTES = [
  { to: '/', label: 'Command Center', desc: 'Live multimodal replay stream, Signal DNA health, and guided demo' },
  { to: '/signals', label: 'Signals & Fusion', desc: 'Per-channel weights, Ghost Channel v2, and reveal comparisons' },
  { to: '/failures', label: 'Failure Lab', desc: 'Inject precomputed fault-bank scenarios and monitor recovery phases' },
  { to: '/bench', label: 'Research Bench', desc: 'DEV-only benchmarks, random nulls, calibration, and abstention curves' },
] as const

export function NotFound() {
  return (
    <section
      data-testid="not-found-page"
      className="max-w-2xl mx-auto my-8 tarang-card p-6 md:p-8 bg-white space-y-5 border-[#E6E9EC]"
    >
      <div className="flex items-center gap-3">
        <div className="w-10 h-10 rounded-xl bg-[#0E7C7B] flex items-center justify-center text-white font-mono font-bold text-base shrink-0">
          T
        </div>
        <div>
          <div className="text-[11px] font-mono uppercase tracking-[0.16em] text-[#0A5C5B] font-semibold">
            TARANG (तरंग) · Route Diagnostic
          </div>
          <h1 className="text-xl font-bold text-[#0F1B22]">
            404 — Page Not Found
          </h1>
        </div>
      </div>

      <div className="rounded-xl border border-[#F5921E]/40 bg-[#FFF7ED] p-3.5 flex items-start gap-2.5 text-xs text-[#9A3412]">
        <AlertIcon className="w-4 h-4 shrink-0 mt-0.5" />
        <p>
          This path does not match any active TARANG telemetry console route. No sensor data or
          session state was lost.
        </p>
      </div>

      <div className="space-y-2">
        <h2 className="text-xs font-mono uppercase tracking-wider text-[#475569] font-semibold">
          Valid Console Routes
        </h2>
        <nav aria-label="Valid TARANG routes" className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {VALID_ROUTES.map((route) => (
            <Link
              key={route.to}
              to={route.to}
              className="rounded-xl border border-[#E6E9EC] hover:border-[#0E7C7B] bg-[#F8FAFC] hover:bg-[#F0FDFA] p-3 transition-colors block focus-visible:outline-2"
            >
              <div className="text-xs font-bold text-[#0F1B22]">{route.label}</div>
              <div className="text-[11px] text-[#475569] mt-0.5">{route.desc}</div>
            </Link>
          ))}
        </nav>
      </div>

      <div className="pt-1">
        <Link
          to="/"
          className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-xs font-semibold transition-colors"
        >
          <GridIcon className="w-4 h-4" />
          <span>Back to Command Center</span>
        </Link>
      </div>
    </section>
  )
}
