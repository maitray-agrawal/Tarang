import { useEffect, useState, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router-dom'
import { useTarang } from '../context/TarangContext'
import { AboutModal } from './AboutModal'
import {
  ActivityIcon,
  AlertIcon,
  BeakerIcon,
  BellIcon,
  CloseIcon,
  GridIcon,
  InfoIcon,
  ShieldIcon,
  SlidersIcon,
} from './Icons'
import { KeyboardShortcutsModal } from './KeyboardShortcutsModal'
import { ReplayControlsBar } from './ReplayControlsBar'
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
    isWakingUp,
    isBrowserOnline,
    wsReconnectAttempt,
    isSyntheticDev,
    isOfflineRecording,
    isMobileReadOnly,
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
    speed,
    loopEnabled,
    maxSeq,
    measuredFps,
    elapsedReplayS,
    sourceGapS,
    togglePauseReplay,
    restartReplay,
    changeSpeed,
    toggleLoop,
    seekToSeq,
    retryConnection,
    openDrawer,
    isShortcutsOpen,
    openShortcuts,
    closeShortcuts,
    isAboutOpen,
    openAbout,
    closeAbout,
  } = useTarang()

  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const location = useLocation()

  useEffect(() => {
    const titles: Record<string, string> = {
      '/': 'Command Center | TARANG (तरंग)',
      '/signals': 'Signals & Fusion | TARANG (तरंग)',
      '/failures': 'Failure Lab | TARANG (तरंग)',
      '/bench': 'Research Bench | TARANG (तरंग)',
    }
    document.title = titles[location.pathname] ?? '404 Page Not Found | TARANG (तरंग)'
  }, [location.pathname])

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
          cls: 'bg-[#D7F2EA] text-[#0A5C5B] border-[#0E7C7B]/30',
        }
      case 'polling_fallback':
        return {
          text: 'Polling Fallback (2s)',
          cls: 'bg-[#FFF7ED] text-[#9A3412] border-[#F5921E]/40',
        }
      case 'offline_recording':
        return {
          text: 'Recorded demo session (offline)',
          cls: 'bg-[#FFF7ED] text-[#9A3412] border-[#F5921E]/40',
        }
      case 'disconnected':
        return {
          text: 'API Offline (synthetic_dev)',
          cls: 'bg-[#FEF2F2] text-[#B91C1C] border-[#D64545]/40',
        }
      case 'empty':
        return {
          text: 'API Idle (No Active Run)',
          cls: 'bg-[#F1F5F9] text-[#475569] border-[#E6E9EC]',
        }
      default:
        return {
          text: 'Connecting...',
          cls: 'bg-[#F1F5F9] text-[#475569] border-[#E6E9EC]',
        }
    }
  })()

  const sidebarContent = (
    <div className="flex flex-col justify-between h-full">
      <div>
        <div className="px-5 py-5 border-b border-white/10 flex items-start justify-between gap-2">
          <div>
            <div className="flex items-center gap-2.5">
              <div className="w-8 h-8 rounded-lg bg-[#0E7C7B] flex items-center justify-center text-white font-mono font-bold text-sm">
                T
              </div>
              <div>
                <div className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#98F2F0]">
                  AstraX Industrial
                </div>
                <div className="flex items-baseline gap-1.5">
                  <div className="text-base font-bold tracking-tight text-white">
                    TARANG
                  </div>
                  <span className="text-xs text-[#98F2F0]/90">तरंग</span>
                </div>
              </div>
            </div>
            <p className="mt-2.5 text-[11px] leading-snug text-slate-300">
              When Sensors Fail, Intelligence Continues.
            </p>
          </div>
          {mobileNavOpen && (
            <button
              type="button"
              onClick={() => setMobileNavOpen(false)}
              aria-label="Close navigation drawer"
              className="lg:hidden w-8 h-8 rounded-lg border border-white/15 text-slate-200 hover:bg-white/10 flex items-center justify-center"
            >
              <CloseIcon className="w-4 h-4" />
            </button>
          )}
        </div>

        <nav aria-label="Primary navigation" className="p-3 space-y-1">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              onClick={() => setMobileNavOpen(false)}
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
                  : 'text-[#FDBA74]'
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

        <button
          type="button"
          onClick={openAbout}
          className="w-full flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-white/15 bg-white/5 hover:bg-white/10 text-slate-100 text-xs font-medium"
        >
          <InfoIcon className="w-3.5 h-3.5" />
          <span>About TARANG &amp; Claims</span>
        </button>
      </div>
    </div>
  )

  return (
    <div className="min-h-screen bg-[#F6F7F8] text-[#0F1B22] flex overflow-x-hidden">
      {/* Desktop Fixed 240px Midnight Sidebar */}
      <aside className="hidden lg:flex fixed inset-y-0 left-0 z-30 w-[240px] bg-[#0B2A33] text-white border-r border-[#081F26] flex-col">
        {sidebarContent}
      </aside>

      {/* Mobile Collapsible Navigation Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <div
            className="fixed inset-0 bg-[#0B2A33]/50"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <aside className="fixed inset-y-0 left-0 z-50 w-[240px] max-w-[85vw] bg-[#0B2A33] text-white border-r border-[#081F26]">
            {sidebarContent}
          </aside>
        </div>
      )}

      {/* Main Content Area offset cleanly on lg+ only */}
      <div className="flex-1 lg:pl-[240px] min-w-0 flex flex-col">
        {/* Sticky Top Header Landmark (wraps selector bar & replay playback controls cleanly) */}
        <header className="sticky top-0 z-20 bg-white/95 backdrop-blur-md border-b border-[#E6E9EC]">
          <div className="min-h-14 px-4 md:px-6 py-2 flex flex-wrap items-center justify-between gap-3 border-b border-[#E6E9EC]">
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <h1 className="text-sm font-bold tracking-tight text-[#0F1B22] lg:sr-only">
                TARANG
              </h1>
              <button
                type="button"
                onClick={() => setMobileNavOpen(true)}
                aria-label="Open navigation menu"
                className="lg:hidden h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] text-xs font-semibold text-[#0F1B22]"
              >
                Menu
              </button>

              <select
                id="machine-select"
                aria-label="Machine selector"
                value={selectedMachineId}
                onChange={(e) => setSelectedMachineId(e.target.value)}
                className="h-8 max-w-[190px] sm:max-w-[260px] rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] px-2.5 text-xs font-mono font-semibold text-[#0F1B22]"
              >
              {machineOptions.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}
                </option>
              ))}
            </select>

            <SourceBadge
              dataOrigin={resolvedOrigin}
              syntheticDev={badgeSyntheticDev}
              offlineRecording={isOfflineRecording}
            />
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

            <span className="hidden 2xl:inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-[11px] font-mono bg-[#F1F5F9] text-[#475569] border border-dashed border-[#7A8791]/50">
              Context: MTConnect Stream Active
            </span>

            <span
              className={`inline-flex items-center px-2.5 py-1 rounded-full text-[11px] font-mono font-medium border ${transportBadge.cls}`}
            >
              {transportBadge.text}
            </span>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={openAbout}
              className="hidden sm:inline-flex items-center gap-1 h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] text-xs font-medium text-[#0F1B22]"
            >
              <InfoIcon className="w-3.5 h-3.5 text-[#0E7C7B]" />
              <span>About</span>
            </button>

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
              title={`Notifications (${alertCount} warnings or errors)`}
              className="relative w-8 h-8 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] flex items-center justify-center text-[#475569]"
            >
              <BellIcon className="w-4 h-4" />
              <span className="sr-only">
                Notifications ({alertCount} warnings or errors)
              </span>
              {alertCount > 0 && (
                <span
                  aria-hidden="true"
                  className="absolute -top-1 -right-1 min-w-[16px] h-4 px-1 rounded-full bg-[#B91C1C] text-white text-[10px] font-mono font-bold flex items-center justify-center"
                >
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
          </div>

          {/* Playback, Run Picker, Speed 1x/2x/4x, Scrubber, Loop & ? Help Bar inside header landmark */}
          <ReplayControlsBar
            runs={runs}
            selectedRunId={selectedRunId}
            onSelectRun={setSelectedRunId}
            isPaused={isPaused}
            onTogglePause={togglePauseReplay}
            onRestart={restartReplay}
            speed={speed}
            onChangeSpeed={changeSpeed}
            currentSeq={currentFrame?.seq ?? 0}
            maxSeq={maxSeq}
            onSeek={seekToSeq}
            loopEnabled={loopEnabled}
            onToggleLoop={toggleLoop}
            onOpenShortcuts={openShortcuts}
            sourceTs={currentFrame?.ts ?? null}
            sourceTStartS={currentFrame?.source_t_start_s ?? null}
            elapsedReplayS={elapsedReplayS}
            measuredFps={measuredFps}
            sourceGapS={sourceGapS}
            disabled={isMobileReadOnly}
          />
        </header>

        {/* Mobile Read-Only Notice (< 640px viewport) */}
        {isMobileReadOnly && (
          <div
            role="status"
            className="mx-4 md:mx-6 mt-3 rounded-lg border border-[#E6E9EC] bg-white px-3 py-2 text-[11px] font-mono text-[#475569]"
          >
            Read-only mobile view active — inspect sensors, charts, and trust state here; switch to desktop for fault injection and playback control.
          </div>
        )}

        {/* Offline Banner */}
        {!isBrowserOnline && (
          <div className="px-4 md:px-6 pt-3">
            <div
              role="alert"
              data-testid="offline-banner"
              className="rounded-xl border border-[#D64545]/40 bg-[#FEF2F2] text-[#991B1B] px-4 py-2.5 flex items-center justify-between gap-3 text-xs"
            >
              <span className="font-semibold">
                Offline — browser network connection unavailable. Live stream paused until connectivity returns.
              </span>
            </div>
          </div>
        )}

        {/* Backend Waking Up Banner (HF Space cold start > 1.8s) */}
        {isWakingUp && connectionMode === 'loading' && (
          <div className="px-4 md:px-6 pt-3">
            <div
              role="status"
              data-testid="backend-waking-banner"
              className="rounded-xl border border-[#0E7C7B]/35 bg-[#F0FDFA] text-[#0A5C5B] px-4 py-2.5 flex items-center justify-between gap-3 text-xs"
            >
              <span className="font-mono font-semibold">
                Backend waking up — waiting for API container. Telemetry will stream automatically once ready.
              </span>
            </div>
          </div>
        )}

        {/* Transport / Polling / WebSocket Reconnect / Offline Recording / synthetic_dev Notice Strip */}
        {(connectionMode === 'polling_fallback' ||
          connectionMode === 'offline_recording' ||
          isSyntheticDev ||
          apiError) && (
          <div className="px-4 md:px-6 pt-3">
            <div
              role="status"
              data-testid={connectionMode === 'offline_recording' ? 'offline-recording-banner' : undefined}
              className={`rounded-xl border px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs ${
                isSyntheticDev || connectionMode === 'disconnected'
                  ? 'bg-[#FEF2F2] border-[#D64545]/35 text-[#991B1B]'
                  : 'bg-[#FFF7ED] border-[#F5921E]/40 text-[#9A3412]'
              }`}
            >
              <div className="flex items-center gap-2.5">
                <AlertIcon className="w-4 h-4 shrink-0" />
                <div>
                  {isSyntheticDev ? (
                    <span className="font-mono font-semibold mr-2 px-1.5 py-0.5 rounded bg-[#B91C1C] text-white text-[10px]">
                      SYNTHETIC_DEV FIXTURE
                    </span>
                  ) : isOfflineRecording ? (
                    <span className="font-mono font-semibold mr-2 px-1.5 py-0.5 rounded bg-[#9A3412] text-white text-[10px]">
                      RECORDED SESSION (OFFLINE)
                    </span>
                  ) : null}
                  <span>
                    {apiError ??
                      (connectionMode === 'polling_fallback'
                        ? 'WebSocket stream unavailable — polling /api/trust/latest every 2s.'
                        : connectionMode === 'offline_recording'
                          ? 'Recorded demo session (offline) — backend unreachable after 10 s; replaying captured backend frames.'
                          : 'Backend unavailable.')}
                  </span>
                  {connectionMode === 'polling_fallback' && wsReconnectAttempt > 0 && (
                    <span className="ml-2 font-mono text-[11px] font-semibold">
                      (WS reconnect attempt #{wsReconnectAttempt})
                    </span>
                  )}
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

        <main className="flex-1 p-4 md:p-6 max-w-[1440px] w-full mx-auto">
          {children}
        </main>
      </div>

      <TrustDrawer />
      <KeyboardShortcutsModal open={isShortcutsOpen} onClose={closeShortcuts} />
      <AboutModal open={isAboutOpen} onClose={closeAbout} />
    </div>
  )
}
