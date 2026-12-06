import { useEffect, useMemo, useState } from 'react'
import { getExperiments } from '../api/client'
import {
  AbstainReasonCard,
  type RiskCoverageContextSummary,
} from '../components/command/AbstainReasonCard'
import { ContextRow } from '../components/command/ContextRow'
import { EventsList } from '../components/command/EventsList'
import { FusionDonut } from '../components/command/FusionDonut'
import { GuidedDemoPanel } from '../components/command/GuidedDemoPanel'
import { HowToReadPanel } from '../components/command/HowToReadPanel'
import { KPIRow } from '../components/command/KPIRow'
import { ModalityStatusStrip } from '../components/command/ModalityStatusStrip'
import { RevealScoreboardCard } from '../components/command/RevealScoreboardCard'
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
import {
  formatGroundTruthLabel,
  isAvailabilityOnlyModel,
  isPhysicalModality,
} from '../utils/modalityMeta'
import { generatePlainStatusSentence } from '../utils/statusSentence'

const SCENARIO_PILLS: Array<{ id: CommandScenario; label: string }> = [
  { id: 'normal', label: 'Normal Operation' },
  { id: 'failed', label: 'One Modality Failed' },
  { id: 'abstained', label: 'Abstained' },
  { id: 'recovering', label: 'Recovering' },
]

let experimentsEndpointUnavailable = false

export function CommandCenter() {
  const {
    connectionMode,
    isLoading,
    isSyntheticDev,
    isOfflineRecording,
    offlineExperiments,
    isMobileReadOnly,
    isPaused,
    apiError,
    runs,
    currentFrame,
    events: streamEvents,
    recoveryStatus,
    reveals,
    syntheticScenario,
    setSyntheticScenario,
    triggerReconnect,
    restartReplay,
    retryConnection,
    openDrawer,
    guidedStep,
    guidedDismissed,
    guidedBusy,
    guidedAction,
    guidedWaitingFor,
    guidedRecoveryComplete,
    setGuidedStep,
    dismissGuidedDemo,
    restartGuidedDemo,
    injectGuidedAcousticNoise,
    injectGuidedSecondFault,
    reconnectAndRecoverGuided,
  } = useTarang()

  // Fetch stored /api/experiments once when available to populate honest risk-coverage context
  const [riskCoverageContext, setRiskCoverageContext] =
    useState<RiskCoverageContextSummary | null>(null)

  useEffect(() => {
    if (
      experimentsEndpointUnavailable ||
      isSyntheticDev ||
      isOfflineRecording ||
      connectionMode === 'loading' ||
      connectionMode === 'disconnected' ||
      connectionMode === 'offline_recording'
    ) {
      return
    }
    let cancelled = false
    getExperiments()
      .then((list) => {
        if (cancelled || !Array.isArray(list) || list.length === 0) return
        const exp = list[0]
        const proposedRow =
          exp.rows.find(
            (r) =>
              r.method.toLowerCase().includes('proposed') ||
              r.method.toLowerCase().includes('tarang'),
          ) ?? exp.rows[0]
        if (proposedRow) {
          setRiskCoverageContext({
            experimentId: exp.id,
            coverage: proposedRow.coverage.mean,
            selectiveRisk: proposedRow.selective_risk.mean,
          })
        }
      })
      .catch(() => {
        // Cache negative status cleanly so route switches don't spam 501 console errors
        experimentsEndpointUnavailable = true
      })
    return () => {
      cancelled = true
    }
  }, [connectionMode, isOfflineRecording, isSyntheticDev])

  const effectiveRiskCoverageContext = useMemo<RiskCoverageContextSummary | null>(() => {
    if (isOfflineRecording && offlineExperiments.length > 0) {
      const exp = offlineExperiments[0]
      const proposedRow =
        exp.rows.find(
          (r) =>
            r.method.toLowerCase().includes('proposed') ||
            r.method.toLowerCase().includes('tarang'),
        ) ?? exp.rows[0]
      if (proposedRow) {
        return {
          experimentId: exp.id,
          coverage: proposedRow.coverage.mean,
          selectiveRisk: proposedRow.selective_risk.mean,
        }
      }
    }
    return riskCoverageContext
  }, [isOfflineRecording, offlineExperiments, riskCoverageContext])

  // Dedicated REST hooks synchronize when polling fallback is active without duplicating WS loads
  const restHooksEnabled = connectionMode === 'polling_fallback'
  const sensorsHook = useSensorsHealth(restHooksEnabled)
  const trustHook = useTrustLatest(restHooksEnabled)
  const eventsHook = useEvents(50, restHooksEnabled)

  if (isLoading && !currentFrame) {
    return (
      <div data-testid="command-center-loading" className="space-y-5">
        <div className="tarang-card h-[86px] animate-pulse bg-white/80" />
        <div className="tarang-card h-[204px] animate-pulse bg-white/80" />
        <div className="tarang-card h-[280px] animate-pulse bg-white/80" />
        <div className="tarang-card h-[106px] animate-pulse bg-white/80" />
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4">
          {Array.from({ length: 5 }).map((_, i) => (
            <div key={i} className="tarang-card h-36 animate-pulse bg-white/80" />
          ))}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-8 tarang-card h-[420px] animate-pulse bg-white/80" />
          <div className="lg:col-span-4 tarang-card h-[420px] animate-pulse bg-white/80" />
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
        <p className="text-xs font-mono text-[#475569]">
          {apiError ??
            'Backend API returned no active replay frames. Start a replay run from the header or retry connection.'}
        </p>
        <div className="flex items-center justify-center gap-2 pt-2">
          <button
            type="button"
            disabled={isMobileReadOnly}
            onClick={() => void restartReplay()}
            className="px-3.5 py-2 rounded-lg bg-[#0E7C7B] text-white text-xs font-semibold hover:bg-[#0A5C5B] disabled:opacity-50"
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

  const effectiveFrame = { ...currentFrame, modalities, trust }
  const plainStatusSentence = generatePlainStatusSentence(
    effectiveFrame,
    recoveryStatus,
    isPaused,
  )
  const activeRunMeta = runs.find((r) => r.run_id === currentFrame.run_id)
  const recordedLabel = formatGroundTruthLabel(activeRunMeta)

  return (
    <div className="space-y-5">
      {/* Live Plain-Language Frame Summary */}
      <section
        aria-label="Live operational status summary"
        aria-live="polite"
        data-testid="live-status-sentence"
        className={`rounded-xl border px-4 py-3 md:min-h-[86px] flex flex-wrap items-center justify-between gap-3 ${
          trust.abstained || isAvailabilityOnlyModel(trust.model_version)
            ? 'bg-[#0B2A33] text-white border-[#081F26]'
            : failedModality
              ? 'bg-[#FFF7ED] text-[#7C2D12] border-[#F5921E]/45'
              : recoveringModality
                ? 'bg-[#F0FDFA] text-[#0B2A33] border-[#0E7C7B]/40'
                : 'bg-white text-[#0F1B22] border-[#E6E9EC]'
        }`}
      >
        <p className="text-sm font-medium leading-snug">{plainStatusSentence}</p>
        {recordedLabel ? (
          <span
            className={`px-2.5 py-1 rounded-md font-mono text-[11px] font-semibold max-w-full whitespace-normal break-words border ${
              trust.abstained || isAvailabilityOnlyModel(trust.model_version)
                ? 'bg-white/10 text-[#98F2F0] border-white/20'
                : 'bg-[#F0FDFA] text-[#0A5C5B] border-[#0E7C7B]/35'
            }`}
          >
            Recorded label (hidden from the model): {recordedLabel}
          </span>
        ) : null}
      </section>

      {/* Guided 4-step interactive demo walkthrough */}
      <GuidedDemoPanel
        currentStep={guidedStep}
        dismissed={guidedDismissed}
        busy={guidedBusy}
        activeAction={guidedAction}
        waitingForState={guidedWaitingFor}
        recoveryComplete={guidedRecoveryComplete}
        recoveryStatus={recoveryStatus}
        readOnlyMobile={isMobileReadOnly}
        onSelectStep={setGuidedStep}
        onInjectAcousticNoise={injectGuidedAcousticNoise}
        onInjectSecondFault={injectGuidedSecondFault}
        onReconnectAndRecover={reconnectAndRecoverGuided}
        onDismiss={dismissGuidedDemo}
        onRestartGuide={restartGuidedDemo}
      />

      {/* Offline synthetic_dev State Switcher (only visible when API is offline) */}
      {isSyntheticDev && (
        <div className="tarang-card px-4 py-3 flex flex-wrap items-center justify-between gap-3 bg-[#F8FAFC]">
          <div className="text-xs">
            <span className="font-mono font-bold text-[#0F1B22]">
              synthetic_dev Scenario Preview:
            </span>
            <span className="ml-2 text-[#475569]">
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

      {/* Unified Intentional Abstention Card or Recovery/Failed Banner */}
      {trust.abstained || isAvailabilityOnlyModel(trust.model_version) ? (
        <AbstainReasonCard
          trust={trust}
          modalities={modalities}
          riskCoverageContext={effectiveRiskCoverageContext}
          onInspect={openDrawer}
        />
      ) : recoveringModality ? (
        <div
          role="status"
          className="rounded-xl p-4 bg-[#F0FDFA] border border-[#0E7C7B] text-[#0B2A33] flex flex-wrap items-center justify-between gap-3"
        >
          <div>
            <div className="text-xs font-mono font-bold uppercase tracking-wider text-[#0A5C5B]">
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
          <span className="px-2.5 py-1 rounded-full bg-[#D7F2EA] text-[#0A5C5B] font-mono text-xs font-semibold">
            Phase: {recoveringModality.recovery_phase}
          </span>
        </div>
      ) : failedModality ? (
        <div
          role="status"
          className="rounded-xl p-4 bg-[#FFF7ED] border border-[#F5921E]/50 text-[#7C2D12] flex flex-wrap items-center justify-between gap-3"
        >
          <div className="flex items-start gap-2.5">
            <DiamondIcon className="w-4 h-4 text-[#B45309] mt-0.5 shrink-0" />
            <div>
              <div className="text-xs font-mono font-bold uppercase tracking-wider">
                ONE MODALITY FAILED — Ghost Channel Inferred ({failedModality.modality})
              </div>
              <p className="text-xs mt-0.5">
                {failedModality.modality} failure ({failedModality.failure_type}); Ghost Channel
                v2 holds temporary history-based INFERRED bounds (useful for short gaps; observed=false).
              </p>
            </div>
          </div>
          {!isMobileReadOnly && (
            <button
              type="button"
              onClick={() => void triggerReconnect(failedModality.modality)}
              className="px-3 py-1.5 rounded-lg bg-[#0E7C7B] text-white text-xs font-semibold hover:bg-[#0A5C5B]"
            >
              Start Reconnect Handshake
            </button>
          )}
        </div>
      ) : null}

      <ContextRow
        machine={machine}
        runId={currentFrame.run_id}
        windowId={currentFrame.window_id}
        recordedLabel={recordedLabel}
        variant={panelVariant}
      />

      <KPIRow
        trust={trust}
        modalities={modalities}
        events={events}
        variant={panelVariant}
      />

      <ModalityStatusStrip modalities={modalities} ghost={ghost} />

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8 space-y-5 min-w-0">
          <SignalChart
            signals={signals}
            modalities={modalities}
            ghost={ghost}
            abstained={trust.abstained}
            variant={panelVariant}
          />
          <RevealScoreboardCard reveals={reveals} />
          <SensorHealthList
            modalities={modalities}
            recoveryStatus={recoveryStatus}
            onReconnect={isMobileReadOnly ? undefined : (m) => void triggerReconnect(m)}
            variant={panelVariant}
          />
          <HowToReadPanel />
        </div>

        <div className="lg:col-span-4 space-y-5 min-w-0">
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

      <footer className="pt-2 pb-4 text-center text-[11px] font-mono text-[#475569]">
        {isSyntheticDev
          ? 'synthetic_dev fixture active for layout preview — runtime/replay metrics bind to TARANG API.'
          : isOfflineRecording
            ? 'Recorded demo session (offline) — captured real backend frames replayed while API is unreachable (never presented as live).'
            : 'TARANG Replay Telemetry · Values bound directly to StreamFrame & TrustEnvelope API contracts.'}
      </footer>
    </div>
  )
}
