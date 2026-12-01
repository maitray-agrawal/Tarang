import type {
  MachineInfo,
  RecoveryStatusItem,
  StreamFrame,
} from '../api/types'
import type { ReplayRunSummary } from '../api/client'

export type CommandScenario = 'normal' | 'failed' | 'abstained' | 'recovering'

export interface SyntheticFrameBundle {
  scenario: CommandScenario
  label: string
  description: string
  frame: StreamFrame
  history: StreamFrame[]
  recovery: RecoveryStatusItem[]
}

export const SYNTHETIC_DEV_MACHINES: MachineInfo[] = [
  {
    id: 'CNC MILL / VM20i (synthetic_dev)',
    spindle_rpm: 8200,
    feed_mm_min: 1200,
    tool: 'T04 · 12mm Carbide Endmill (OK)',
  },
]

export const SYNTHETIC_DEV_RUNS: ReplayRunSummary[] = [
  {
    run_id: 'synthetic_dev-vm20i-r07',
    label: 'VM20i Run r07 — Replay Fixture (synthetic_dev)',
    machine_id: 'CNC MILL / VM20i (synthetic_dev)',
    split: 'test',
    duration_s: 360,
    window_count: 180,
    synthetic_dev: true,
  },
]

function makeWave(length: number, freq: number, amp: number, bias = 0, flat = false): number[] {
  if (flat) return Array.from({ length }, () => 0)
  return Array.from({ length }, (_, idx) => {
    const t = idx / length
    return Number(
      (
        bias +
        amp * Math.sin(2 * Math.PI * freq * t) +
        amp * 0.28 * Math.cos(2 * Math.PI * freq * 2.5 * t)
      ).toFixed(4),
    )
  })
}

function buildStepSeries(length: number, base = 1200): number[] {
  return Array.from({ length }, (_, idx) => (idx > length * 0.6 ? base + 120 : base))
}

export function buildSyntheticScenario(scenario: CommandScenario): SyntheticFrameBundle {
  const baseMachine: MachineInfo = {
    id: 'CNC MILL / VM20i (synthetic_dev)',
    spindle_rpm: 8200,
    feed_mm_min: 1200,
    tool: scenario === 'abstained' ? 'T04 · Verification Paused' : 'T04 · 12mm Carbide Endmill',
  }

  const tsNow = '2026-12-01T14:32:05Z'

  if (scenario === 'normal') {
    const frame: StreamFrame = {
      seq: 120,
      ts: tsNow,
      run_id: 'synthetic_dev-vm20i-r07',
      window_id: 'synthetic_dev-r07-w0120',
      source: 'replay',
      data_origin: 'replay',
      machine: baseMachine,
      modalities: [
        {
          modality: 'vibration',
          availability: 'observed',
          reliability: 0.96,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0.42,
        },
        {
          modality: 'acoustic',
          availability: 'observed',
          reliability: 0.94,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0.34,
        },
        {
          modality: 'current',
          availability: 'observed',
          reliability: 0.95,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0.24,
        },
        {
          modality: 'mtconnect',
          availability: 'observed',
          reliability: 1.0,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0,
        },
      ],
      trust: {
        state: 'normal',
        probs: { normal: 0.942, abnormal: 0.041, defective_tool: 0.017 },
        confidence: 0.942,
        uncertainty: 0.07,
        abstained: false,
        abstain_reason: null,
        observed_count: 3,
        inferred_count: 0,
        model_version: 'tarang-0.1.0-synthetic_dev',
        data_origin: 'replay',
      },
      signals: {
        vibration: makeWave(48, 4.5, 0.85),
        acoustic: makeWave(48, 3.2, 1.4, 48),
        current: makeWave(48, 2.0, 0.4, 14.8),
        mtconnect: buildStepSeries(48, 1200),
      },
      ghost: { modality: 'vibration', inferred: false, uncertainty: 0.07 },
      events: [
        {
          ts: '2026-12-01T14:32:03Z',
          level: 'info',
          modality: null,
          message: '[synthetic_dev] Replay window r07-w0120 synchronized across 3 physical channels',
          kind: 'info',
        },
      ],
    }

    return {
      scenario,
      label: 'Normal Operation',
      description: 'All 3 physical channels observed; Ghost Channel generator idle.',
      frame,
      history: buildHistoryFrames(frame),
      recovery: [
        { modality: 'vibration', recovery_phase: 'healthy', ghost_error: null },
        { modality: 'acoustic', recovery_phase: 'healthy', ghost_error: null },
        { modality: 'current', recovery_phase: 'healthy', ghost_error: null },
        { modality: 'mtconnect', recovery_phase: 'healthy', ghost_error: null },
      ],
    }
  }

  if (scenario === 'failed') {
    const frame: StreamFrame = {
      seq: 132,
      ts: tsNow,
      run_id: 'synthetic_dev-vm20i-r07',
      window_id: 'synthetic_dev-r07-w0132',
      source: 'replay',
      data_origin: 'replay',
      machine: baseMachine,
      modalities: [
        {
          modality: 'vibration',
          availability: 'missing',
          reliability: 0.0,
          failure_type: 'dropout',
          recovery_phase: 'failed',
          provenance: 'inferred',
          weight: 0.08,
        },
        {
          modality: 'acoustic',
          availability: 'observed',
          reliability: 0.91,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0.54,
        },
        {
          modality: 'current',
          availability: 'observed',
          reliability: 0.96,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0.38,
        },
        {
          modality: 'mtconnect',
          availability: 'observed',
          reliability: 1.0,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0,
        },
      ],
      trust: {
        state: 'normal',
        probs: { normal: 0.836, abnormal: 0.118, defective_tool: 0.046 },
        confidence: 0.836,
        uncertainty: 0.24,
        abstained: false,
        abstain_reason: null,
        observed_count: 2,
        inferred_count: 1,
        model_version: 'tarang-0.1.0-synthetic_dev',
        data_origin: 'replay',
      },
      signals: {
        vibration: makeWave(48, 4.5, 0.8, 0, true),
        acoustic: makeWave(48, 3.6, 1.8, 49.2),
        current: makeWave(48, 2.0, 0.42, 14.8),
        mtconnect: buildStepSeries(48, 1200),
      },
      ghost: { modality: 'vibration', inferred: true, uncertainty: 0.21 },
      events: [
        {
          ts: '2026-12-01T14:32:01Z',
          level: 'warn',
          modality: 'vibration',
          message: '[synthetic_dev] Vibration dropout detected — Ghost Channel inference active',
          kind: 'failure',
        },
        {
          ts: '2026-12-01T14:31:55Z',
          level: 'info',
          modality: null,
          message: '[synthetic_dev] Fusion weights rebalanced (AE 54%, Current 38%, Ghost Vib 8%)',
          kind: 'info',
        },
      ],
    }

    return {
      scenario,
      label: 'One Modality Failed',
      description: 'Vibration dropped out; Ghost Channel supplies Inferred embedding safely below abstention gate.',
      frame,
      history: buildHistoryFrames(frame),
      recovery: [
        { modality: 'vibration', recovery_phase: 'failed', ghost_error: null },
        { modality: 'acoustic', recovery_phase: 'healthy', ghost_error: null },
        { modality: 'current', recovery_phase: 'healthy', ghost_error: null },
        { modality: 'mtconnect', recovery_phase: 'healthy', ghost_error: null },
      ],
    }
  }

  if (scenario === 'abstained') {
    const frame: StreamFrame = {
      seq: 144,
      ts: tsNow,
      run_id: 'synthetic_dev-vm20i-r07',
      window_id: 'synthetic_dev-r07-w0144',
      source: 'replay',
      data_origin: 'replay',
      machine: baseMachine,
      modalities: [
        {
          modality: 'vibration',
          availability: 'missing',
          reliability: 0.0,
          failure_type: 'dropout',
          recovery_phase: 'failed',
          provenance: 'inferred',
          weight: 0.14,
        },
        {
          modality: 'acoustic',
          availability: 'degraded',
          reliability: 0.18,
          failure_type: 'saturation',
          recovery_phase: 'failed',
          provenance: 'inferred',
          weight: 0.08,
        },
        {
          modality: 'current',
          availability: 'observed',
          reliability: 0.92,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0.78,
        },
        {
          modality: 'mtconnect',
          availability: 'observed',
          reliability: 1.0,
          failure_type: 'none',
          recovery_phase: 'healthy',
          provenance: 'observed',
          weight: 0,
        },
      ],
      trust: {
        state: 'abnormal',
        probs: { normal: 0.418, abnormal: 0.362, defective_tool: 0.22 },
        confidence: 0.418,
        uncertainty: 0.79,
        abstained: true,
        abstain_reason:
          'Confidence 41.8% < 65.0% threshold and ensemble uncertainty 0.79 > 0.50 limit across dual-sensor failure.',
        observed_count: 1,
        inferred_count: 2,
        model_version: 'tarang-0.1.0-synthetic_dev',
        data_origin: 'replay',
      },
      signals: {
        vibration: makeWave(48, 4.5, 0.8, 0, true),
        acoustic: Array.from({ length: 48 }, () => 85.0),
        current: makeWave(48, 2.0, 0.45, 14.8),
        mtconnect: buildStepSeries(48, 1200),
      },
      ghost: { modality: 'vibration', inferred: true, uncertainty: 0.79 },
      events: [
        {
          ts: '2026-12-01T14:32:04Z',
          level: 'error',
          modality: null,
          message: '[synthetic_dev] ABSTENTION triggered: insufficient evidence (uncertainty 0.79)',
          kind: 'abstain',
        },
        {
          ts: '2026-12-01T14:32:00Z',
          level: 'warn',
          modality: 'acoustic',
          message: '[synthetic_dev] Acoustic saturation detected during concurrent vibration dropout',
          kind: 'failure',
        },
      ],
    }

    return {
      scenario,
      label: 'Abstained',
      description: 'Dual physical failure collapses evidence; epistemic guard abstains explicitly.',
      frame,
      history: buildHistoryFrames(frame),
      recovery: [
        { modality: 'vibration', recovery_phase: 'failed', ghost_error: null },
        { modality: 'acoustic', recovery_phase: 'failed', ghost_error: null },
        { modality: 'current', recovery_phase: 'healthy', ghost_error: null },
        { modality: 'mtconnect', recovery_phase: 'healthy', ghost_error: null },
      ],
    }
  }

  // scenario === 'recovering'
  const frame: StreamFrame = {
    seq: 158,
    ts: tsNow,
    run_id: 'synthetic_dev-vm20i-r07',
    window_id: 'synthetic_dev-r07-w0158',
    source: 'replay',
    data_origin: 'replay',
    machine: baseMachine,
    modalities: [
      {
        modality: 'vibration',
        availability: 'degraded',
        reliability: 0.62,
        failure_type: 'none',
        recovery_phase: 'restoring',
        provenance: 'observed',
        weight: 0.22,
      },
      {
        modality: 'acoustic',
        availability: 'observed',
        reliability: 0.93,
        failure_type: 'none',
        recovery_phase: 'healthy',
        provenance: 'observed',
        weight: 0.44,
      },
      {
        modality: 'current',
        availability: 'observed',
        reliability: 0.95,
        failure_type: 'none',
        recovery_phase: 'healthy',
        provenance: 'observed',
        weight: 0.34,
      },
      {
        modality: 'mtconnect',
        availability: 'observed',
        reliability: 1.0,
        failure_type: 'none',
        recovery_phase: 'healthy',
        provenance: 'observed',
        weight: 0,
      },
    ],
    trust: {
      state: 'normal',
      probs: { normal: 0.897, abnormal: 0.072, defective_tool: 0.031 },
      confidence: 0.897,
      uncertainty: 0.14,
      abstained: false,
      abstain_reason: null,
      observed_count: 3,
      inferred_count: 0,
      model_version: 'tarang-0.1.0-synthetic_dev',
      data_origin: 'replay',
    },
    signals: {
      vibration: makeWave(48, 4.5, 0.82),
      acoustic: makeWave(48, 3.2, 1.4, 48.2),
      current: makeWave(48, 2.0, 0.4, 14.8),
      mtconnect: buildStepSeries(48, 1200),
    },
    ghost: { modality: 'vibration', inferred: false, uncertainty: 0.14 },
    events: [
      {
        ts: '2026-12-01T14:32:05Z',
        level: 'info',
        modality: 'vibration',
        message: '[synthetic_dev] Vibration restoring handshake at 50% weight ramp (Ghost MSE 0.041)',
        kind: 'recovery',
      },
    ],
  }

  return {
    scenario,
    label: 'Recovering (Handshake Active)',
    description: 'Vibration passed probation and is restoring physical weight against Ghost cross-check.',
    frame,
    history: buildHistoryFrames(frame),
    recovery: [
      { modality: 'vibration', recovery_phase: 'restoring', ghost_error: 0.041 },
      { modality: 'acoustic', recovery_phase: 'healthy', ghost_error: null },
      { modality: 'current', recovery_phase: 'healthy', ghost_error: null },
      { modality: 'mtconnect', recovery_phase: 'healthy', ghost_error: null },
    ],
  }
}

function buildHistoryFrames(latest: StreamFrame): StreamFrame[] {
  const nominal = [0.42, 0.34, 0.24]
  const target = latest.modalities.slice(0, 3).map((m) => m.weight)
  return Array.from({ length: 12 }, (_, idx) => {
    const ratio = idx / 11
    const vibW = nominal[0] + (target[0] - nominal[0]) * ratio
    const aeW = nominal[1] + (target[1] - nominal[1]) * ratio
    const curW = Math.max(0, 1 - vibW - aeW)
    return {
      ...latest,
      seq: Math.max(0, latest.seq - (11 - idx)),
      window_id: `synthetic_dev-r07-w0${String(Math.max(100, latest.seq - (11 - idx)))}`,
      modalities: [
        { ...latest.modalities[0], weight: Number(vibW.toFixed(3)) },
        { ...latest.modalities[1], weight: Number(aeW.toFixed(3)) },
        { ...latest.modalities[2], weight: Number(curW.toFixed(3)) },
        latest.modalities[3],
      ],
    }
  })
}
