import { useState } from 'react'
import {
  deleteFailure,
  postFailure,
  runWhatIf,
  type WhatIfResponse,
} from '../api/client'
import type { FaultSpec } from '../api/types'
import { FaultInjectionBuilder } from '../components/failure/FaultInjectionBuilder'
import { MultiTrackReplayTimeline } from '../components/failure/MultiTrackReplayTimeline'
import { RecoveryHandshakeStepper } from '../components/failure/RecoveryHandshakeStepper'
import { ScenarioComparisonTable } from '../components/failure/ScenarioComparisonTable'
import { useTarang } from '../context/TarangContext'

const DEFAULT_FAULT_SPEC: FaultSpec = {
  modality: 'vibration',
  type: 'dropout',
  severity: 0.85,
  start_s: 120,
  duration_s: 30,
  seed: 42,
}

export function FailureLab() {
  const {
    currentFrame,
    recoveryStatus,
    selectedRunId,
    isSyntheticDev,
    setSyntheticScenario,
    triggerReconnect,
  } = useTarang()

  const [spec, setSpec] = useState<FaultSpec>(DEFAULT_FAULT_SPEC)
  const [activeFaultId, setActiveFaultId] = useState<string | null>(null)
  const [injectedFault, setInjectedFault] = useState<FaultSpec | null>(null)
  const [whatIfResult, setWhatIfResult] = useState<WhatIfResponse | null>(null)
  const [whatIfError, setWhatIfError] = useState<string | null>(null)
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState<boolean>(false)

  const handleRun = async () => {
    setBusy(true)
    setStatusMessage(null)
    setWhatIfError(null)
    setInjectedFault(spec)

    if (isSyntheticDev) {
      setSyntheticScenario('failed')
      setStatusMessage(
        `Applied [synthetic_dev] preview fault (${spec.modality} / ${spec.type}).`,
      )
      setBusy(false)
      return
    }

    try {
      const created = await postFailure(spec)
      setActiveFaultId(created.fault_id)
      setStatusMessage(`Injected fault ${created.fault_id}.`)
      try {
        const comparison = await runWhatIf({
          faults: [spec],
          run_id: selectedRunId || currentFrame?.run_id || 'default',
        })
        setWhatIfResult(comparison)
      } catch (whatIfErr) {
        setWhatIfError(
          whatIfErr instanceof Error
            ? whatIfErr.message
            : 'Scenario baseline comparison failed.',
        )
      }
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : 'Fault injection failed.')
    } finally {
      setBusy(false)
    }
  }

  const handleClear = async () => {
    setBusy(true)
    setStatusMessage(null)
    setWhatIfError(null)
    setWhatIfResult(null)
    setInjectedFault(null)

    if (isSyntheticDev) {
      setSyntheticScenario('normal')
      setActiveFaultId(null)
      setStatusMessage('Cleared [synthetic_dev] preview fault.')
      setBusy(false)
      return
    }

    if (activeFaultId) {
      try {
        await deleteFailure(activeFaultId)
        setStatusMessage(`Cleared fault ${activeFaultId}.`)
      } catch (err) {
        setStatusMessage(err instanceof Error ? err.message : 'Failed to clear fault.')
      }
    }
    setActiveFaultId(null)
    setBusy(false)
  }

  if (!currentFrame) {
    return (
      <div className="tarang-card p-8 text-center text-xs font-mono text-[#5B6B75]">
        Failure Lab requires an active replay stream or backend connection.
      </div>
    )
  }

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-lg font-bold text-[#0F1B22]">
          Failure Lab &amp; Recovery Handshake
        </h2>
        <p className="text-xs text-[#5B6B75]">
          Seeded multi-modal fault injection sandbox, replay timeline bands, and probation-to-healthy reconnection protocol
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-3">
          <FaultInjectionBuilder
            spec={spec}
            onChange={setSpec}
            onRun={() => void handleRun()}
            onClear={() => void handleClear()}
            busy={busy}
            activeFaultId={activeFaultId}
            statusMessage={statusMessage}
          />
        </div>

        <div className="lg:col-span-5">
          <MultiTrackReplayTimeline frame={currentFrame} activeFault={injectedFault} />
        </div>

        <div className="lg:col-span-4">
          <RecoveryHandshakeStepper
            modalities={currentFrame.modalities}
            recoveryStatus={recoveryStatus}
            selectedModality={spec.modality}
            onReconnect={(m) => void triggerReconnect(m)}
          />
        </div>
      </div>

      <ScenarioComparisonTable
        result={whatIfResult}
        error={whatIfError}
        loading={busy}
        isOfflineSynthetic={isSyntheticDev}
      />
    </div>
  )
}
