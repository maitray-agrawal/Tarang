export type Modality = 'vibration' | 'acoustic' | 'power' | 'mtconnect'
export type Availability = 'observed' | 'degraded' | 'missing'
export type Provenance = 'observed' | 'inferred'
export type FailureType =
  | 'none'
  | 'dropout'
  | 'intermittent'
  | 'noise'
  | 'drift'
  | 'saturation'
  | 'flatline'
  | 'stale'
  | 'contradiction'
export type MachineState = 'normal' | 'abnormal' | 'defective_tool'
export type RecoveryPhase = 'healthy' | 'failed' | 'probation' | 'restoring'
export type Source = 'replay' | 'live'
export type EventLevel = 'info' | 'warn' | 'error'
export type EventKind =
  | 'failure'
  | 'recovery'
  | 'abstain'
  | 'info'
  | 'reconstruction_reveal'

export interface HealthResponse {
  status: string
  version: string
  model_loaded: boolean
}

export interface VersionResponse {
  version: string
  git_sha: string
  build_time: string
  model_version: string
  reconstruction_method: string
}

export interface MachineInfo {
  id: string
  spindle_rpm: number
  feed_mm_min: number
  tool: string
}

export interface ModalityStatus {
  modality: Modality
  availability: Availability
  reliability: number
  failure_type: FailureType
  recovery_phase: RecoveryPhase
  provenance: Provenance
  weight: number
}

export interface TrustEnvelope {
  state: MachineState
  probs: Record<MachineState, number>
  confidence: number
  uncertainty: number
  abstained: boolean
  abstain_reason: string | null
  observed_count: number
  inferred_count: number
  model_version: string
  data_origin: Source
}

export interface SystemEvent {
  ts: string
  level: EventLevel
  modality: Modality | null
  message: string
  kind: EventKind
  details?: Record<string, unknown> | null
}

export interface ReconstructionReveal {
  modality: Modality
  window_id: string
  method: string
  gap_length: number
  primary_feature: string
  estimated_value: number
  observed_value: number
  interval_low: number
  interval_high: number
  primary_abs_error: number
  primary_inside_band: boolean
  nrmse: number
  mae: number
  interval_hit_rate: number
  observed_at: string
}

export interface GhostStatus {
  modality: Modality
  inferred: boolean
  uncertainty: number
  observed?: boolean
  inferred_features?: Record<string, number> | null
  interval_low?: Record<string, number> | null
  interval_high?: Record<string, number> | null
  method?: string | null
  gap_length?: number
  coverage_target?: number
  summary_metric_name?: string | null
  summary_value?: number | null
  summary_low?: number | null
  summary_high?: number | null
}

export interface ReconstructionLatestResponse {
  observed: boolean
  inferred: boolean
  method: string
  conformal_target_coverage: number
  run_id: string
  window_id: string
  active_ghost: GhostStatus | null
  modalities_meta: Record<string, unknown>
  reveals: ReconstructionReveal[]
}

export interface StreamFrame {
  seq: number
  ts: string
  run_id: string
  window_id: string
  source: Source
  data_origin: Source
  observed?: boolean
  machine: MachineInfo
  modalities: ModalityStatus[]
  trust: TrustEnvelope
  signals: Record<string, number[]>
  ghost: GhostStatus | null
  reconstruction_reveal?: ReconstructionReveal[]
  events: SystemEvent[]
  latency_ms?: number | null
  source_t_start_s?: number | null
  source_t_end_s?: number | null
  next_hop_s?: number | null
  replay_speed?: number | null
  replay_paused?: boolean | null
  replay_loop?: boolean | null
  recording?: boolean
}

export interface FaultSpec {
  modality: Modality
  type: FailureType
  severity: number
  start_s: number
  duration_s: number | null
  seed: number
}

export interface FaultCreatedResponse {
  fault_id: string
}

export interface ReconnectRequest {
  modality: Modality
}

export interface ReconnectResponse {
  modality: Modality
  recovery_phase: RecoveryPhase
}

export interface RecoveryStatusItem {
  modality: Modality
  recovery_phase: RecoveryPhase
  ghost_error: number | null
  latency_ms?: number | null
}

export interface MetricSummary {
  mean: number
  std: number
}

export interface ExperimentRow {
  method: string
  macro_f1: MetricSummary
  pr_auc: MetricSummary
  ece: MetricSummary
  brier: MetricSummary
  coverage: MetricSummary
  selective_risk: MetricSummary
  retention: MetricSummary
}

export interface RiskCoverageCurve {
  method: string
  points: [number, number][]
}

export interface ExperimentResult {
  id: string
  name: string
  seeds: number
  rows: ExperimentRow[]
  risk_coverage: RiskCoverageCurve[]
  config_hash: string
  created_at: string
}
