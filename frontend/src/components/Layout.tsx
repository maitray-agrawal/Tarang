import { type ReactNode } from 'react'
import { NavLink } from 'react-router-dom'
import { useTarang } from '../context/TarangContext'
import {
  ActivityIcon,
  AlertIcon,
  BeakerIcon,
  BellIcon,
  GridIcon,
  ShieldIcon,
  SlidersIcon,
} from './Icons'
import { SourceBadge } from './SourceBadge'
import { TrustDrawer } from './TrustDrawer'

const NAV_ITEMS = [
  { to: '/', label: 'Command Center', icon: GridIcon, end: true },
  { to: '/signals', label: 'Signals & Fusion', icon: ActivityIcon, end: false },
  { to: '/failures', label: 'Failure Lab', icon: SlidersIcon, end: false },
  { to: '/bench', label: 'Research Bench', icon: BeakerIcon, end: false },
] as const

export function Layout({ children }: { children: ReactNode }) {
  const {
    connectionMode,
    isSyntheticDev,
    dataOrigin,
    apiError,
    health,
    machines,
    selectedMachineId,
    setSelectedMachineId,
    timeRange,
    setTimeRange,
    runs,
    selectedRunId,
    setSelectedRunId,
    currentFrame,
    events,
    isPaused,
    togglePauseReplay,
    restartReplay,
    retryConnection,
    openDrawer,
  } = useTarang()

  const resolvedOrigin =
    dataOrigin === 'synthetic_dev'
      ? 'synthetic_dev'
      : (currentFrame?.data_origin ?? currentFrame?.source ?? 'replay')
  const frameSyntheticFlag = (
    currentFrame as ({ synthetic_dev?: boolean } | null)
  )?.synthetic_dev
  const activeRunSynthetic =
    runs.find((r) => r.run_id === currentFrame?.run_id)?.synthetic_dev === true
  const badgeSyntheticDev =
    frameSyntheticFlag !== undefined
      ? Boolean(frameSyntheticFlag)
      : activeRunSynthetic || isSyntheticDev
  const isLiveTelemetry = resolvedOrigin === 'live'
  const legacyStreamLabel = isLiveTelemetry ? 'LIVE' : 'REPLAY'
  const machineOptions =
    machines.length > 0
      ? machines
      : [{ id: selectedMachineId, spindle_rpm: 0, feed_mm_min: 0, tool: '' }]
  const alertCount = events.filter(
    (e) => e.level === 'warn' || e.level === 'error',
  ).length

  const transportBadge = (() => {
    switch (connectionMode) {
      case 'ws_connected':
        return {
          text: 'WS Stream Active',
          cls: 'bg-[#D7F2EA] text-[#0E7C7B] border-[#0E7C7B]/30',
        }
      case 'polling_fallback':
        return {
          text: 'Polling Fallback (2s)',
          cls: 'bg-[#FFF7ED] text-[#B45309] border-[#F5921E]/40',
        }
      case 'disconnected':
        return {
          text: 'API Offline (synthetic_dev)',
          cls: 'bg-[#FEF2F2] text-[#D64545] border-[#D64545]/40',
        }
      case 'empty':
        return {
          text: 'API Idle (No Active Run)',
          cls: 'bg-[#F1F5F9] text-[#5B6B75] border-[#E6E9EC]',
        }
      default:
        return {
          text: 'Connecting...',
          cls: 'bg-[#F1F5F9] text-[#5B6B75] border-[#E6E9EC]',
        }
    }
  })()

  return (
    <div className="min-h-screen bg-[#F6F7F8] text-[#0F1B22] flex">
      {/* Fixed 240px Midnight Sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 w-[240px] bg-[#0B2A33] text-white border-r border-[#081F26] flex flex-col justify-between">
        <div>
          <div className="px-5 py-5 border-b border-white/10">
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-[#0E7C7B] flex items-center justify-center text-white font-mono font-bold text-sm">
                T
              </div>
              <div>
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#98F2F0]">
                  AstraX Industrial
                </div>
                <div className="flex items-baseline gap-1.5">
                  <h1 className="text-base font-bold tracking-tight text-white">
                    TARANG
                  </h1>
                  <span className="text-xs text-[#98F2F0]/80">तरंग</span>
                </div>
              </div>
            </div>
            <p className="mt-2.5 text-[11px] leading-snug text-slate-300">
              When Sensors Fail, Intelligence Continues.
            </p>
          </div>

          <nav aria-label="Primary navigation" className="p-3 space-y-1">
            {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  [
                    'flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-[13px] font-medium transition-colors',
                    isActive
                      ? 'bg-[#0E7C7B] text-white shadow-sm'
                      : 'text-slate-300 hover:bg-white/10 hover:text-white',
                  ].join(' ')
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="p-4 border-t border-white/10 space-y-2.5 text-xs">
          <div className="rounded-lg bg-white/5 border border-white/10 p-3 space-y-1.5">
            <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-slate-300">
              <span>Engine Status</span>
              <span
                className={
                  health?.model_loaded
                    ? 'text-[#98F2F0]'
                    : 'text-[#F5921E]'
                }
              >
                {health?.model_loaded ? 'LOADED' : isSyntheticDev ? 'FIXTURE' : 'STANDBY'}
              </span>
            </div>
            <div className="font-mono text-[11px] text-white truncate">
              {currentFrame?.trust.model_version ?? health?.version ?? 'tarang-0.1.0'}
            </div>
            <div className="text-[11px] text-slate-300">
              Ghost Channel:{' '}
              <span className="font-mono font-medium text-white">
                {currentFrame?.ghost?.inferred ? 'Active' : 'Idle'}
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Area offset by 240px sidebar */}
      <div className="flex-1 pl-[240px] min-w-0 flex flex-col">
        {/* Sticky Top Header Bar */}
        <header className="sticky top-0 z-20 h-16 bg-white/95 backdrop-blur-md border-b border-[#E6E9EC] px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 min-w-0">
            <select
              id="machine-select"
              aria-label="Machine selector"
              value={selectedMachineId}
              onChange={(e) => setSelectedMachineId(e.target.value)}
              className="h-8 max-w-[210px] rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] px-2.5 text-xs font-mono font-semibold text-[#0F1B22]"
            >
              {machineOptions.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}
                </option>
              ))}
            </select>

            <SourceBadge dataOrigin={resolvedOrigin} syntheticDev={badgeSyntheticDev} />
            <span className="sr-only">{legacyStreamLabel}</span>

            <select
              aria-label="Time range selector"
              value={timeRange}
              onChange={(e) => setTimeRange(e.target.value)}
              className="hidden md:block h-8 rounded-lg border border-[#E6E9EC] bg-white px-2 text-xs font-mono text-[#0F1B22]"
            >
              <option value="5m">Last 5 Min</option>
              <option value="15m">Last 15 Min</option>
              <option value="30m">Last 30 Min</option>
            </select>

            <span className="hidden xl:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-mono bg-[#F1F5F9] text-[#5B6B75] border border-dashed border-[#7A8791]/50">
              Context: MTConnect Stream Active
            </span>

            <span
              className={`inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-mono font-medium border ${transportBadge.cls}`}
            >
              {transportBadge.text}
            </span>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {runs.length > 0 && (
              <div className="hidden lg:flex items-center gap-1.5">
                <select
                  aria-label="Replay run selector"
                  value={selectedRunId}
                  onChange={(e) => setSelectedRunId(e.target.value)}
                  className="h-8 max-w-[180px] rounded-lg border border-[#E6E9EC] bg-white px-2 text-xs font-mono text-[#0F1B22]"
                >
                  {runs.map((run) => (
                    <option key={run.run_id} value={run.run_id}>
                      {run.label ?? run.run_id}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => void togglePauseReplay()}
                  className="h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] text-xs font-medium text-[#0F1B22]"
                >
                  {isPaused ? 'Resume' : 'Pause'}
                </button>
                <button
                  type="button"
                  onClick={() => void restartReplay()}
                  className="h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] text-xs font-medium text-[#0F1B22]"
                >
                  Restart
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={openDrawer}
              className="inline-flex items-center gap-1.5 h-8 px-3 rounded-lg bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-xs font-semibold transition-colors"
            >
              <ShieldIcon className="w-3.5 h-3.5" />
              <span>Trust Envelope</span>
            </button>

            <button
              type="button"
              aria-label={`Notifications (${alertCount} warnings or errors)`}
              className="relative w-8 h-8 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] flex items-center justify-center text-[#5B6B75]"
            >
              <BellIcon className="w-4 h-4" />
              {alertCount > 0 && (
                <span className="absolute -top-1 -right-1 min-w-[16px] h-4 px-1 rounded-full bg-[#D64545] text-white text-[10px] font-mono font-bold flex items-center justify-center">
                  {alertCount}
                </span>
              )}
            </button>

            <div
              className="w-8 h-8 rounded-full bg-[#0B2A33] text-white text-[11px] font-mono font-semibold flex items-center justify-center"
              title="Operator Console"
            >
              OP
            </div>
          </div>
        </header>

        {/* Transport / Offline / synthetic_dev Notice Strip */}
        {(connectionMode === 'polling_fallback' || isSyntheticDev || apiError) && (
          <div className="px-6 pt-4">
            <div
              role="status"
              className={`rounded-xl border px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs ${
                isSyntheticDev || connectionMode === 'disconnected'
                  ? 'bg-[#FEF2F2] border-[#D64545]/35 text-[#991B1B]'
                  : 'bg-[#FFF7ED] border-[#F5921E]/40 text-[#92400E]'
              }`}
            >
              <div className="flex items-center gap-2.5">
                <AlertIcon className="w-4 h-4 shrink-0" />
                <div>
                  {isSyntheticDev ? (
                    <span className="font-mono font-semibold mr-2 px-1.5 py-0.5 rounded bg-[#D64545] text-white text-[10px]">
                      SYNTHETIC_DEV FIXTURE
                    </span>
                  ) : null}
                  <span>
                    {apiError ??
                      (connectionMode === 'polling_fallback'
                        ? 'WebSocket stream unavailable — polling /api/trust/latest every 2s.'
                        : 'Backend unavailable.')}
                  </span>
                  {isSyntheticDev && (
                    <span className="ml-1.5 text-[11px] opacity-90">
                      (Fallback preview only — genuine API telemetry unavailable.)
                    </span>
                  )}
                </div>
              </div>
              <button
                type="button"
                onClick={retryConnection}
                className="px-2.5 py-1 rounded-md bg-white border border-current/25 font-semibold text-[11px] hover:bg-white/80"
              >
                Retry Connection
              </button>
            </div>
          </div>
        )}

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>

      <TrustDrawer />
    </div>
  )
}
