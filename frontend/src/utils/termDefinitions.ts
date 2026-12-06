export type TarangTermKey =
  | 'confidence'
  | 'uncertainty'
  | 'sensorHealth'
  | 'fusionWeight'
  | 'observedVsInferred'
  | 'abstain'
  | 'recoveryPhases'
  | 'calibrationCaveat'

export interface TermDefinition {
  label: string
  shortText: string
}

export const TERM_DEFINITIONS: Record<TarangTermKey, TermDefinition> = {
  confidence: {
    label: 'Calibrated Confidence',
    shortText:
      'Calibrated maximum class probability after temperature scaling (calibrated, near-uniform in this dataset; 0–100%), kept strictly separate from ensemble uncertainty.',
  },
  uncertainty: {
    label: 'Ensemble Uncertainty',
    shortText:
      'Normalized ensemble predictive entropy (0.00–1.00) capturing model disagreement across surviving channels.',
  },
  sensorHealth: {
    label: 'Sensor health',
    shortText:
      'Health score P(healthy) from the Signal DNA fault detector (0.00–1.00), not the probability that a machine-state prediction is right.',
  },
  fusionWeight: {
    label: 'Fusion weight',
    shortText:
      'Dynamic modality share assigned by reliability-conditioned fusion; degraded or failed channels shift toward 0% across physical sensors.',
  },
  observedVsInferred: {
    label: 'Observed vs Inferred',
    shortText:
      'Solid OBSERVED traces come directly from physical sensors. Dashed INFERRED traces with shaded 90% conformal bands are temporary running-mean history estimates (observed=false) used only until reconnection reveals real sensor readings.',
  },
  abstain: {
    label: 'Abstain',
    shortText:
      'Intentional refusal to emit a class label driven by Signal DNA sensor-health sufficiency (< 2 healthy physical sensors or missing calibrated model); confidence cannot rank errors.',
  },
  calibrationCaveat: {
    label: 'Near-Uniform Calibration Caveat',
    shortText:
      'Temperature scaling reaches the upper search bound (~10.0), making posteriors near-uniform (E1 ECE near UniformRandomNull). Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health.',
  },
  recoveryPhases: {
    label: 'Recovery phases',
    shortText:
      'Reconnection lifecycle: Failed -> Probation (shadow check) -> Restoring (gradual fusion weight ramp) -> Healthy.',
  },
}
