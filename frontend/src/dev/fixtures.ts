import type {
  RecoveryStatusItem,
  StreamFrame,
  TrustEnvelope,
} from '../api/types'
import {
  buildSyntheticScenario,
  SYNTHETIC_DEV_MACHINES,
  SYNTHETIC_DEV_RUNS,
  type CommandScenario,
} from '../fixtures/syntheticDev'

export type DevOrigin = 'synthetic_dev'

export type DevTrustEnvelope = Omit<TrustEnvelope, 'data_origin'> & {
  data_origin: DevOrigin
}

export type DevStreamFrame = Omit<StreamFrame, 'data_origin' | 'trust'> & {
  data_origin: DevOrigin
  trust: DevTrustEnvelope
}

export interface DevFixtureBundle {
  scenario: CommandScenario
  label: string
  description: string
  frame: DevStreamFrame
  history: DevStreamFrame[]
  recovery: RecoveryStatusItem[]
}

export const DEV_MACHINES = SYNTHETIC_DEV_MACHINES
export const DEV_RUNS = SYNTHETIC_DEV_RUNS

export function isFixtureModeEnabled(): boolean {
  return import.meta.env.VITE_USE_FIXTURES === '1'
}

export function buildDevFixtureScenario(scenario: CommandScenario): DevFixtureBundle {
  const base = buildSyntheticScenario(scenario)
  const toDevFrame = (frame: StreamFrame): DevStreamFrame => ({
    ...frame,
    data_origin: 'synthetic_dev',
    trust: {
      ...frame.trust,
      data_origin: 'synthetic_dev',
    },
  })

  return {
    scenario: base.scenario,
    label: base.label,
    description: base.description,
    frame: toDevFrame(base.frame),
    history: base.history.map(toDevFrame),
    recovery: base.recovery,
  }
}
