import type {
  ExperimentResult,
  FaultCreatedResponse,
  FaultSpec,
  HealthResponse,
  MachineInfo,
  Modality,
  ModalityStatus,
  ReconnectResponse,
  ReconstructionLatestResponse,
  RecoveryStatusItem,
  StreamFrame,
  SystemEvent,
  TrustEnvelope,
  VersionResponse,
} from './types'

const BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'
).replace(/\/$/, '')

export interface ReplayRunSummary {
  run_id: string
  label?: string
  ground_truth_label?: string
  class_counts?: Record<string, number>
  machine_id?: string
  split?: string
  duration_s?: number
  window_count?: number
  synthetic_dev?: boolean
}

export interface ReplayStartRequest {
  run_id: string
  speed?: number
  loop?: boolean
}

export interface FusionWeightsResponse {
  weights: Partial<Record<Modality, number>>
  history?: Array<{
    seq: number
    ts: string
    weights: Partial<Record<Modality, number>>
  }>
}

export interface WhatIfRequest {
  faults: FaultSpec[]
  run_id: string
}

export interface WhatIfBaselineRow {
  method: string
  macro_f1: number
  ece: number
  coverage: number
  guard_action?: string
}

export interface WhatIfResponse {
  run_id: string
  rows: WhatIfBaselineRow[]
  synthetic_dev?: boolean
}

export class ApiHttpError extends Error {
  readonly status: number
  readonly path: string

  constructor(status: number, statusText: string, path: string) {
    super(`API ${status} ${statusText} for ${path}`)
    this.name = 'ApiHttpError'
    this.status = status
    this.path = path
  }
}

function createClientSessionId(): string {
  const bytes = new Uint8Array(8)
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes)
  } else {
    for (let i = 0; i < bytes.length; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256)
    }
  }
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
  return `tarang_${hex}`
}

const CLIENT_SESSION_ID = createClientSessionId()

export function getClientSessionId(): string {
  return CLIENT_SESSION_ID
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      'X-Session-ID': CLIENT_SESSION_ID,
      ...init?.headers,
    },
  })
  if (!response.ok) {
    throw new ApiHttpError(response.status, response.statusText, path)
  }
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

export function getApiBaseUrl(): string {
  return BASE_URL
}

export function getWebSocketUrl(path = '/ws/stream'): string {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`
  const sep = normalizedPath.includes('?') ? '&' : '?'
  const withSession = `${normalizedPath}${sep}session_id=${encodeURIComponent(CLIENT_SESSION_ID)}`
  if (BASE_URL.startsWith('https://')) {
    return `wss://${BASE_URL.slice('https://'.length)}${withSession}`
  }
  if (BASE_URL.startsWith('http://')) {
    return `ws://${BASE_URL.slice('http://'.length)}${withSession}`
  }
  return `ws://localhost:8000${withSession}`
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health')
}

export function getMachines(): Promise<MachineInfo[]> {
  return request<MachineInfo[]>('/api/machines')
}

export function getRuns(): Promise<ReplayRunSummary[]> {
  return request<ReplayRunSummary[]>('/api/runs')
}

export function startReplay(payload: ReplayStartRequest): Promise<void> {
  return request<void>('/api/replay/start', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function pauseReplay(): Promise<void> {
  return request<void>('/api/replay/pause', { method: 'POST' })
}

export function resumeReplay(): Promise<void> {
  return request<void>('/api/replay/resume', { method: 'POST' })
}

export function seekReplay(seq: number): Promise<void> {
  return request<void>('/api/replay/seek', {
    method: 'POST',
    body: JSON.stringify({ seq }),
  })
}

export function getReplayCurrent(): Promise<StreamFrame> {
  return request<StreamFrame>('/api/replay/current')
}

export function setReplaySpeed(
  speed: number,
): Promise<{ speed: number; seq: number; interval_seconds: number }> {
  return request<{ speed: number; seq: number; interval_seconds: number }>(
    '/api/replay/speed',
    {
      method: 'POST',
      body: JSON.stringify({ speed }),
    },
  )
}

export function setReplayLoop(loop: boolean): Promise<{ loop: boolean; seq: number }> {
  return request<{ loop: boolean; seq: number }>('/api/replay/loop', {
    method: 'POST',
    body: JSON.stringify({ loop }),
  })
}

export function getSensorsHealth(): Promise<ModalityStatus[]> {
  return request<ModalityStatus[]>('/api/sensors/health')
}

export function getFusionWeights(): Promise<FusionWeightsResponse> {
  return request<FusionWeightsResponse>('/api/fusion/weights')
}

export function getTrustLatest(): Promise<TrustEnvelope> {
  return request<TrustEnvelope>('/api/trust/latest')
}

export function getTrustByWindow(windowId: string): Promise<TrustEnvelope> {
  return request<TrustEnvelope>(`/api/trust/${encodeURIComponent(windowId)}`)
}

export function postFailure(spec: FaultSpec): Promise<FaultCreatedResponse> {
  return request<FaultCreatedResponse>('/api/failures', {
    method: 'POST',
    body: JSON.stringify(spec),
  })
}

export function deleteFailure(faultId: string): Promise<void> {
  return request<void>(`/api/failures/${encodeURIComponent(faultId)}`, {
    method: 'DELETE',
  })
}

export function reconnect(modality: Modality): Promise<ReconnectResponse> {
  return request<ReconnectResponse>('/api/recovery/reconnect', {
    method: 'POST',
    body: JSON.stringify({ modality }),
  })
}

export function getRecoveryStatus(): Promise<RecoveryStatusItem[]> {
  return request<RecoveryStatusItem[]>('/api/recovery/status')
}

export function runWhatIf(payload: WhatIfRequest): Promise<WhatIfResponse> {
  return request<WhatIfResponse>('/api/whatif/run', {
    method: 'POST',
    body: JSON.stringify(payload),
  })
}

export function getExperiments(): Promise<ExperimentResult[]> {
  return request<ExperimentResult[]>('/api/experiments')
}

export function getExperimentById(id: string): Promise<ExperimentResult> {
  return request<ExperimentResult>(`/api/experiments/${encodeURIComponent(id)}`)
}

export function getEvents(limit = 50): Promise<SystemEvent[]> {
  return request<SystemEvent[]>(`/api/events?limit=${limit}`)
}

export function getReconstructionLatest(): Promise<ReconstructionLatestResponse> {
  return request<ReconstructionLatestResponse>('/api/reconstruction/latest')
}

export function getVersion(): Promise<VersionResponse> {
  return request<VersionResponse>('/version')
}
