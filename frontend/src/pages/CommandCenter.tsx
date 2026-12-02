import { ContextRow } from '../components/command/ContextRow'
import { EventsList } from '../components/command/EventsList'
import { FusionDonut } from '../components/command/FusionDonut'
import { KPIRow } from '../components/command/KPIRow'
import { SensorHealthList } from '../components/command/SensorHealthList'
import { SignalChart } from '../components/command/SignalChart'
import { TrustEnvelopeCard } from '../components/command/TrustEnvelopeCard'
import { WhatIfPanel } from '../components/command/WhatIfPanel'
import { DiamondIcon } from '../components/Icons'
import type { UiVariant } from '../components/StatusChip'
import { useTarang } from '../context/TarangContext'
import type { CommandScenario } from '../fixtures/syntheticDev'
import { useEvents } from '../hooks/useEvents'
import { useSensorsHealth } from '../hooks/useSensorsHealth'
import { useTrustLatest } from '../hooks/useTrustLatest'
import { isAvailabilityOnlyModel, isPhysicalModality } from '../utils/modalityMeta'

const SCENARIO_PILLS: Array<{ id: CommandScenario; label: string }> = [
  { id: 'normal', label: 'Normal Operation' },
  { id: 'failed', label: 'One Modality Failed' },
  { id: 'abstained', label: 'Abstained' },
  { id: 'recovering', label: 'Recovering' },
]

export function CommandCenter() {
  const {
    connectionMode,
    isLoading,
    isSyntheticDev,
    apiError,
    currentFrame,
    events: streamEvents,
    recoveryStatus,
    syntheticScenario,
    setSyntheticScenario,
    triggerReconnect,
    restartReplay,
    retryConnection,
    openDrawer,
  } = useTarang()

  // Dedicated REST hooks synchronize when polling fallback is active without duplicating WS loads
  const restHooksEnabled = connectionMode === 'polling_fallback'
  const sensorsHook = useSensorsHealth(restHooksEnabled)
  const trustHook = useTrustLatest(restHooksEnabled)
  const eventsHook = useEvents(50, restHooksEnabled)

  if (isLoading && !currentFrame) {
    return (
      <div data-testid="command-center-loading" className="space-y-4">
        <div className="tarang-card h-14 animate-pulse bg-white/70" />
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4">
          {Array.from({ length: 5 }).map((_, i) => (
            <div key={i} className="tarang-card h-32 animate-pulse bg-white/70" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-8 tarang-card h-96 animate-pulse bg-white/70" />
          <div className="lg:col-span-4 tarang-card h-96 animate-pulse bg-white/70" />
        </div>
      </div>
    )
  }

  if (!currentFrame) {
    const isEmpty = connectionMode === 'empty'
    return (
      <div className="tarang-card p-8 text-center space-y-3">
        <h2 className="text-base font-bold text-[#0F1B22]">
          {isEmpty ? 'No Active Replay Window' : 'Telemetry Unavailable'}
        </h2>
        <p className="text-xs font-mono text-[#5B6B75]">
          {apiError ??
            'Backend API returned no active replay frames. Start a replay run from the header or retry connection.'}
        </p>
        <div className="flex items-center justify-center gap-2 pt-2">
          <button
            type="button"
            onClick={() => void restartReplay()}
            className="px-3.5 py-2 rounded-lg bg-[#0E7C7B] text-white text-xs font-semibold hover:bg-[#0A5C5B]"
          >
            Start Replay
          </button>
          <button
            type="button"
            onClick={retryConnection}
            className="px-3.5 py-2 rounded-lg border border-[#E6E9EC] bg-white text-[#0F1B22] text-xs font-semibold hover:bg-[#F8FAFC]"
          >
            Retry Connection
          </button>
        </div>
      </div>
    )
  }

  const modalities =
    restHooksEnabled && sensorsHook.data.length > 0
      ? sensorsHook.data
      : currentFrame.modalities
  const trust =
    restHooksEnabled && trustHook.data ? trustHook.data : currentFrame.trust
  const events =
    restHooksEnabled && eventsHook.data.length > 0 ? eventsHook.data : streamEvents
  const { machine, signals, ghost } = currentFrame

  const physical = modalities.filter((m) => isPhysicalModality(m.modality))
  const recoveringModality = physical.find(
    (m) => m.recovery_phase === 'probation' || m.recovery_phase === 'restoring',
  )
  const failedModality = physical.find(
    (m) => m.availability === 'missing' || m.provenance === 'inferred',
  )
  const recoveringItem = recoveringModality
    ? recoveryStatus.find((r) => r.modality === recoveringModality.modality)
    : undefined

  const panelVariant: UiVariant = trust.abstained
    ? 'abstained'
    : recoveringModality
      ? 'recovering'
      : failedModality
        ? 'failed'
        : physical.some((m) => m.availability === 'degraded')
          ? 'degraded'
          : 'healthy'

  return (
    <div className="space-y-5">
      {/* Offline synthetic_dev State Switcher (only visible when API is offline) */}
      {isSyntheticDev && (
        <div className="tarang-card px-4 py-3 flex flex-wrap items-center justify-between gap-3 bg-[#F8FAFC]">
          <div className="text-xs">
            <span className="font-mono font-bold text-[#0F1B22]">
              synthetic_dev Scenario Preview:
            </span>
            <span className="ml-2 text-[#5B6B75]">
              Inspect all 4 required operational states while backend is offline.
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {SCENARIO_PILLS.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => setSyntheticScenario(s.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${
                  syntheticScenario === s.id
                    ? 'bg-[#0B2A33] text-white'
                    : 'bg-white border border-[#E6E9EC] text-[#0F1B22] hover:bg-[#F1F5F9]'
                }`}
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Operational State Alert Strip */}
      {trust.abstained ? (
        <div
          role="alert"
          className="rounded-xl p-4 bg-abstained-hatch text-white border border-slate-700 flex flex-wrap items-center justify-between gap-3"
        >
          <div>
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-[#FCA5A5]">
              {isAvailabilityOnlyModel(trust.model_version)
                ? 'ABSTAINED — Insufficient evidence: no calibrated model yet'
                : 'ABSTAINED — Insufficient Evidence'}
            </div>
            <p className="text-xs text-slate-200 mt-0.5">
              {trust.abstain_reason ??
                'Uncertainty exceeded threshold or calibrated confidence collapsed.'}
            </p>
          </div>
          <button
            type="button"
            onClick={openDrawer}
            className="px-3 py-1.5 rounded-lg bg-white text-[#0B2A33] text-xs font-semibold hover:bg-slate-100"
          >
            Inspect Decision Boundary
          </button>
        </div>
      ) : recoveringModality ? (
        <div
          role="status"
          className="rounded-xl p-4 bg-[#F0FDFA] border border-[#0E7C7B] text-[#0B2A33] flex flex-wrap items-center justify-between gap-3"
        >
          <div>
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-[#0E7C7B]">
              RECOVERY HANDSHAKE ACTIVE — {recoveringModality.modality.toUpperCase()} (
              {recoveringModality.recovery_phase.toUpperCase()})
            </div>
            <p className="text-xs text-[#0F1B22] mt-0.5">
              Physical signal reconnected and cross-checked against Ghost Channel
              {recoveringItem?.ghost_error !== null && recoveringItem?.ghost_error !== undefined
                ? ` (Ghost MSE: ${recoveringItem.ghost_error.toFixed(3)})`
                : ''}
              . Fusion weight ramp active.
            </p>
          </div>
          <span className="px-2.5 py-1 rounded-full bg-[#D7F2EA] text-[#0E7C7B] font-mono text-xs font-semibold">
            Phase: {recoveringModality.recovery_phase}
          </span>
        </div>
      ) : failedModality ? (
        <div
          role="status"
          className="rounded-xl p-4 bg-[#FFF7ED] border border-[#F5921E]/50 text-[#7C2D12] flex flex-wrap items-center justify-between gap-3"
        >
          <div className="flex items-start gap-2.5">
            <DiamondIcon className="w-4 h-4 text-[#F5921E] mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider">
                ONE MODALITY FAILED — Ghost Channel Inferred ({failedModality.modality})
              </div>
              <p className="text-xs mt-0.5">
                {failedModality.modality} failure ({failedModality.failure_type}); Ghost Channel
                maintains cross-modal inference safely within uncertainty limits.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => void triggerReconnect(failedModality.modality)}
            className="px-3 py-1.5 rounded-lg bg-[#0E7C7B] text-white text-xs font-semibold hover:bg-[#0A5C5B]"
          >
            Start Reconnect Handshake
          </button>
        </div>
      ) : null}

      <ContextRow
        machine={machine}
        runId={currentFrame.run_id}
        windowId={currentFrame.window_id}
        variant={panelVariant}
      />

      <KPIRow
        trust={trust}
        modalities={modalities}
        events={events}
        variant={panelVariant}
      />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8 space-y-5">
          <SignalChart
            signals={signals}
            modalities={modalities}
            ghost={ghost}
            abstained={trust.abstained}
            variant={panelVariant}
          />
          <SensorHealthList
            modalities={modalities}
            onReconnect={(m) => void triggerReconnect(m)}
            variant={panelVariant}
          />
        </div>

        <div className="lg:col-span-4 space-y-5">
          <FusionDonut modalities={modalities} variant={panelVariant} />
          <TrustEnvelopeCard
            trust={trust}
            onInspect={openDrawer}
            variant={panelVariant}
          />
          <EventsList events={events} variant={panelVariant} />
          <WhatIfPanel variant={panelVariant} />
        </div>
      </div>

      <footer className="pt-2 pb-4 text-center text-[11px] font-mono text-[#5B6B75]">
        {isSyntheticDev
          ? 'synthetic_dev fixture active for layout preview — runtime/replay metrics bind to TARANG API.'
          : 'TARANG Replay Telemetry · Values bound directly to StreamFrame & TrustEnvelope API contracts.'}
      </footer>
    </div>
  )
}
