import type {
  Availability,
  FailureType,
  MachineState,
  Modality,
  ModalityStatus,
  RecoveryPhase,
} from '../api/types'

export const PHYSICAL_MODALITIES: readonly Modality[] = [
  'vibration',
  'acoustic',
  'power',
] as const

export const ALL_MODALITIES: readonly Modality[] = [
  'vibration',
  'acoustic',
  'power',
  'mtconnect',
] as const

export const FAULT_TYPES: readonly FailureType[] = [
  'dropout',
  'noise',
  'drift',
  'saturation',
  'flatline',
  'stale',
  'intermittent',
  'contradiction',
] as const

export const CORE_FAULT_TYPES: readonly FailureType[] = [
  'dropout',
  'noise',
  'drift',
  'saturation',
  'flatline',
  'stale',
] as const

export interface FaultPresetOption {
  id: string
  label: string
  modality: Modality
  type: FailureType
  headline?: boolean
}

export const FAULT_PRESETS: readonly FaultPresetOption[] = [
  { id: 'noise_acoustic', label: 'Acoustic Noise', modality: 'acoustic', type: 'noise', headline: true },
  { id: 'drop_vibration', label: 'Drop Vibration', modality: 'vibration', type: 'dropout' },
  { id: 'drop_acoustic', label: 'Drop Acoustic', modality: 'acoustic', type: 'dropout' },
  { id: 'drop_power', label: 'Drop Power', modality: 'power', type: 'dropout' },
  { id: 'drift_vibration', label: 'Drift Vibration', modality: 'vibration', type: 'drift' },
  { id: 'saturation_vibration', label: 'Saturation Vibration', modality: 'vibration', type: 'saturation' },
  { id: 'intermittent_power', label: 'Intermittent Power', modality: 'power', type: 'intermittent' },
  { id: 'stale_power', label: 'Stale Power', modality: 'power', type: 'stale' },
]

export const VALID_TYPES_BY_MODALITY: Record<Modality, readonly FailureType[]> = {
  acoustic: ['noise', 'dropout'],
  vibration: ['dropout', 'drift', 'saturation'],
  power: ['dropout', 'intermittent', 'stale'],
  mtconnect: [],
}

export interface ModalityDisplayMeta {
  id: Modality
  label: string
  shortLabel: string
  sensorTag: string
  unit: string
  color: string
  badgeBg: string
  badgeText: string
  badgeBorder: string
  isPhysical: boolean
  description: string
}

export const MODALITY_META: Record<Modality, ModalityDisplayMeta> = {
  vibration: {
    id: 'vibration',
    label: 'Vibration (Triaxial Piezo)',
    shortLabel: 'Vibration',
    sensorTag: 'VIB-ACC-Z · 100 Hz Resampled',
    unit: 'm/s²',
    color: '#0E7C7B',
    badgeBg: 'bg-[#D7F2EA]',
    badgeText: 'text-[#0E7C7B]',
    badgeBorder: 'border-[#0E7C7B]/30',
    isPhysical: true,
    description: 'Physical accelerometer channel',
  },
  acoustic: {
    id: 'acoustic',
    label: 'Acoustic Emission (150 kHz)',
    shortLabel: 'Acoustic',
    sensorTag: 'AE-RSN-09 · Envelope RMS',
    unit: 'dB AE',
    color: '#F5921E',
    badgeBg: 'bg-[#FFF7ED]',
    badgeText: 'text-[#B45309]',
    badgeBorder: 'border-[#F5921E]/40',
    isPhysical: true,
    description: 'Physical high-frequency acoustic sensor',
  },
  power: {
    id: 'power',
    label: 'Electrical power (W)',
    shortLabel: 'Power',
    sensorTag: 'PWR-MTC-03 · Controller true_power',
    unit: 'W',
    color: '#1F6FEB',
    badgeBg: 'bg-[#EFF6FF]',
    badgeText: 'text-[#1D4ED8]',
    badgeBorder: 'border-[#1F6FEB]/35',
    isPhysical: true,
    description: 'Controller-reported electrical power (W) via MTConnect',
  },
  mtconnect: {
    id: 'mtconnect',
    label: 'MTConnect (Context — Telemetry only)',
    shortLabel: 'MTConnect',
    sensorTag: 'NC Controller Context · Not a physical sensor',
    unit: 'Context',
    color: '#7A8791',
    badgeBg: 'bg-[#F1F5F9]',
    badgeText: 'text-[#475569]',
    badgeBorder: 'border-[#7A8791]/40 border-dashed',
    isPhysical: false,
    description: 'Contextual controller metadata (spindle, feed, tool); not a physical sensor',
  },
}

export const AVAILABILITY_ONLY_MODEL_VERSION = 'tarang-dataset-availability-only'
export const INSUFFICIENT_EVIDENCE_LABEL = 'Insufficient evidence: no calibrated model yet'

export function isAvailabilityOnlyModel(
  modelVersion: string | undefined | null,
): boolean {
  return modelVersion === AVAILABILITY_ONLY_MODEL_VERSION
}

export function formatGroundTruthLabel(
  run?: { ground_truth_label?: string; label?: string } | null,
): string | null {
  if (!run) return null
  const rawTruth = run.ground_truth_label?.trim().toLowerCase()
  const inferredFromLabel =
    rawTruth ||
    (() => {
      const lbl = run.label?.toLowerCase() ?? ''
      if (lbl.includes('defective_tool')) return 'defective_tool'
      if (lbl.includes('abnormal')) return 'abnormal'
      if (lbl.includes('normal')) return 'normal'
      return ''
    })()

  switch (inferredFromLabel) {
    case 'normal':
      return 'normal cutting'
    case 'abnormal':
      return 'abnormal cutting'
    case 'defective_tool':
      return 'defective tool'
    default:
      return null
  }
}

export function isPhysicalModality(modality: Modality): boolean {
  return modality !== 'mtconnect'
}

export function formatMachineState(
  state: MachineState,
  abstained: boolean,
  modelVersion?: string | null,
): string {
  if (isAvailabilityOnlyModel(modelVersion)) {
    return INSUFFICIENT_EVIDENCE_LABEL
  }
  if (abstained) return 'ABSTAINED'
  switch (state) {
    case 'normal':
      return 'Normal Cutting'
    case 'abnormal':
      return 'Abnormal Behavior'
    case 'defective_tool':
      return 'Defective Tool'
  }
}

export function getHealthChipLabel(m: ModalityStatus): string {
  if (!isPhysicalModality(m.modality)) {
    return m.availability === 'missing' ? 'UNAVAILABLE' : 'CONTEXT'
  }
  if (m.recovery_phase === 'probation') return 'PROBATION'
  if (m.recovery_phase === 'restoring') return 'RECOVERING'
  if (m.availability === 'missing' || m.recovery_phase === 'failed') return 'FAILED'
  if (m.availability === 'degraded') return 'DEGRADED'
  return 'OK'
}

export function getHealthChipClasses(label: string): string {
  switch (label) {
    case 'OK':
      return 'bg-[#D7F2EA] text-[#0A5C5B] border border-[#0E7C7B]/30'
    case 'DEGRADED':
    case 'PROBATION':
      return 'bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/40'
    case 'RECOVERING':
      return 'bg-[#F0FDFA] text-[#0A5C5B] border border-[#0E7C7B]'
    case 'FAILED':
      return 'bg-[#FEF2F2] text-[#991B1B] border border-[#D64545]/40'
    case 'CONTEXT':
      return 'bg-[#F1F5F9] text-[#475569] border border-dashed border-[#7A8791]/60'
    default:
      return 'bg-[#F1F5F9] text-[#475569] border border-[#E6E9EC]'
  }
}

export function getUncertaintyBand(uncertainty: number): {
  label: string
  toneClass: string
} {
  if (uncertainty <= 0.3) {
    return { label: 'Low (Safe ≤ 0.50)', toneClass: 'text-[#0A5C5B] bg-[#D7F2EA]' }
  }
  if (uncertainty <= 0.5) {
    return { label: 'Moderate (≤ 0.50)', toneClass: 'text-[#9A3412] bg-[#FFF7ED]' }
  }
  return { label: 'High (> 0.50 Gate)', toneClass: 'text-[#991B1B] bg-[#FEF2F2]' }
}

export function formatFailureType(failureType: FailureType): string {
  if (failureType === 'none') return 'Nominal'
  return failureType.charAt(0).toUpperCase() + failureType.slice(1)
}

export function formatRecoveryPhase(phase: RecoveryPhase): string {
  return phase.charAt(0).toUpperCase() + phase.slice(1)
}

export function formatAvailability(availability: Availability): string {
  switch (availability) {
    case 'observed':
      return 'Observed'
    case 'degraded':
      return 'Degraded'
    case 'missing':
      return 'Missing'
  }
}

export function computeSignalStats(samples: number[] | undefined): {
  rms: number
  peak: number
  driftProxy: number
  isFlat: boolean
} {
  if (!samples || samples.length === 0) {
    return { rms: 0, peak: 0, driftProxy: 0, isFlat: true }
  }
  let sqSum = 0
  let maxAbs = 0
  let minVal = samples[0]
  let maxVal = samples[0]
  for (const val of samples) {
    sqSum += val * val
    const abs = Math.abs(val)
    if (abs > maxAbs) maxAbs = abs
    if (val < minVal) minVal = val
    if (val > maxVal) maxVal = val
  }
  const rms = Math.sqrt(sqSum / samples.length)
  const mid = Math.floor(samples.length / 2)
  const firstHalf = samples.slice(0, Math.max(1, mid))
  const secondHalf = samples.slice(Math.max(1, mid))
  const meanA = firstHalf.reduce((a, b) => a + b, 0) / firstHalf.length
  const meanB = secondHalf.reduce((a, b) => a + b, 0) / secondHalf.length
  return {
    rms,
    peak: maxAbs,
    driftProxy: Math.abs(meanB - meanA),
    isFlat: maxVal - minVal < 1e-4,
  }
}

/**
 * Simple DFT magnitude spectrum over real signal samples (half-spectrum).
 */
export function computeSpectrumBins(samples: number[] | undefined): number[] {
  if (!samples || samples.length < 4) return [0, 0, 0, 0]
  const n = Math.min(samples.length, 64)
  const bins = Math.floor(n / 2)
  const magnitudes: number[] = []
  for (let k = 1; k <= bins; k++) {
    let re = 0
    let im = 0
    for (let t = 0; t < n; t++) {
      const angle = (2 * Math.PI * k * t) / n
      re += samples[t] * Math.cos(angle)
      im -= samples[t] * Math.sin(angle)
    }
    magnitudes.push(Math.sqrt(re * re + im * im) / n)
  }
  return magnitudes
}
