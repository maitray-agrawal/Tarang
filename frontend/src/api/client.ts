import type {
  ExperimentResult,
  FaultCreatedResponse,
  FaultSpec,
  HealthResponse,
  Modality,
  ModalityStatus,
  ReconnectResponse,
  TrustEnvelope,
} from './types'

const BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000'
).replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE_URL}${path}`, {
    headers: {
      'Content-Type': 'application/json',
      ...init?.headers,
    },
    ...init,
  })
  if (!response.ok) {
    throw new Error(`API ${response.status} ${response.statusText} for ${path}`)
  }
  return (await response.json()) as T
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/health')
}

export function getSensorsHealth(): Promise<ModalityStatus[]> {
  return request<ModalityStatus[]>('/api/sensors/health')
}

export function getTrustLatest(): Promise<TrustEnvelope> {
  return request<TrustEnvelope>('/api/trust/latest')
}

export function postFailure(spec: FaultSpec): Promise<FaultCreatedResponse> {
  return request<FaultCreatedResponse>('/api/failures', {
    method: 'POST',
    body: JSON.stringify(spec),
  })
}

export function reconnect(modality: Modality): Promise<ReconnectResponse> {
  return request<ReconnectResponse>('/api/recovery/reconnect', {
    method: 'POST',
    body: JSON.stringify({ modality }),
  })
}

export function getExperiments(): Promise<ExperimentResult[]> {
  return request<ExperimentResult[]>('/api/experiments')
}
