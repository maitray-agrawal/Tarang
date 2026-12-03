import type { Modality, ModalityStatus, RecoveryStatusItem, StreamFrame } from '../api/types'
import { formatMachineState, isAvailabilityOnlyModel, isPhysicalModality, MODALITY_META } from './modalityMeta'

function joinHumanList(items: string[]): string {
  if (items.length === 0) return 'none'
  if (items.length === 1) return items[0]
  if (items.length === 2) return `${items[0]} and ${items[1]}`
  return `${items.slice(0, -1).join(', ')}, and ${items[items.length - 1]}`
}

function modalityWord(mod: Modality): string {
  return MODALITY_META[mod].shortLabel
}

/**
 * Generate a plain-language single-sentence status strictly from actual StreamFrame state.
 * Never claims a healthy/recovered/failing state unless reflected in modalities & trust.
 */
export function generatePlainStatusSentence(
  frame: StreamFrame,
  recoveryStatus: RecoveryStatusItem[] = [],
  isPaused = false,
): string {
  const physical = frame.modalities.filter((m: ModalityStatus) => isPhysicalModality(m.modality))
  const failed = physical.filter(
    (m) => m.availability === 'missing' || m.recovery_phase === 'failed',
  )
  const degraded = physical.filter(
    (m) =>
      m.availability === 'degraded' &&
      m.recovery_phase !== 'failed' &&
      m.recovery_phase !== 'probation' &&
      m.recovery_phase !== 'restoring',
  )
  const recovering = physical.filter(
    (m) => m.recovery_phase === 'probation' || m.recovery_phase === 'restoring',
  )
  const observed = physical.filter((m) => m.availability === 'observed')
  const inferred = physical.filter((m) => m.provenance === 'inferred')

  const availabilityOnly = isAvailabilityOnlyModel(frame.trust.model_version)
  const abstained = frame.trust.abstained || availabilityOnly
  const survivingLower = joinHumanList(observed.map((m) => modalityWord(m.modality).toLowerCase()))
  const suffix = isPaused ? ' (Replay paused.)' : ''

  if (failed.length > 0) {
    const failedNames = joinHumanList(failed.map((m) => modalityWord(m.modality)))
    const sensorWord = failed.length === 1 ? 'sensor failed' : 'sensors failed'
    const reliesClause =
      observed.length > 0
        ? `TARANG now relies on ${survivingLower} data`
        : 'no physical sensors remain observed'
    const ghostClause =
      inferred.length > 0 ? ' (with Ghost Channel fallback)' : ''
    const confClause = availabilityOnly
      ? 'confidence is withheld (no calibrated classifier)'
      : frame.trust.confidence < 0.7 || frame.trust.uncertainty >= 0.35
        ? 'confidence is reduced'
        : `calibrated confidence is ${(frame.trust.confidence * 100).toFixed(1)}%`
    const decisionClause = abstained
      ? 'prediction withheld'
      : `state estimate: ${formatMachineState(frame.trust.state, frame.trust.abstained, frame.trust.model_version)}`
    return `${failedNames} ${sensorWord}. ${reliesClause}${ghostClause}; ${confClause}; ${decisionClause}.${suffix}`
  }

  if (recovering.length > 0) {
    const recNames = joinHumanList(recovering.map((m) => modalityWord(m.modality)))
    const phase = recovering[0].recovery_phase
    const recErr = recoveryStatus.find((r) => r.modality === recovering[0].modality)?.ghost_error
    const ghostNote =
      recErr !== null && recErr !== undefined ? ` (Ghost MSE ${recErr.toFixed(3)})` : ''
    const outcome = abstained
      ? 'prediction withheld while validation completes'
      : `re-integrating with ${(frame.trust.confidence * 100).toFixed(1)}% calibrated confidence`
    return `${recNames} sensor is in ${phase} recovery${ghostNote}; ${outcome}.${suffix}`
  }

  if (degraded.length > 0) {
    const degNames = joinHumanList(degraded.map((m) => modalityWord(m.modality)))
    const sensorWord = degraded.length === 1 ? 'sensor degraded' : 'sensors degraded'
    const reliesClause =
      observed.length > 0
        ? `TARANG down-weights noisy data in favor of ${survivingLower}`
        : 'all physical sensors show signal anomalies'
    const decisionClause = abstained
      ? 'prediction withheld'
      : `current estimate: ${formatMachineState(frame.trust.state, frame.trust.abstained, frame.trust.model_version)} (${(frame.trust.confidence * 100).toFixed(1)}% confidence)`
    return `${degNames} ${sensorWord}. ${reliesClause}; ${decisionClause}.${suffix}`
  }

  const allObservedNames = joinHumanList(
    observed.map((m) => modalityWord(m.modality).toLowerCase()),
  )
  if (abstained) {
    return `All physical sensors are observed (${allObservedNames}); prediction withheld because ${
      availabilityOnly
        ? 'no calibrated fusion classifier is loaded'
        : `uncertainty (${frame.trust.uncertainty.toFixed(2)}) or confidence (${(frame.trust.confidence * 100).toFixed(1)}%) did not pass the abstention gate`
    }.${suffix}`
  }

  return `All physical sensors are observed (${allObservedNames}); TARANG predicts ${formatMachineState(
    frame.trust.state,
    frame.trust.abstained,
    frame.trust.model_version,
  )} at ${(frame.trust.confidence * 100).toFixed(1)}% calibrated confidence (uncertainty ${frame.trust.uncertainty.toFixed(2)}).${suffix}`
}
