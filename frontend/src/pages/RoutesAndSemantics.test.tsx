import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ExperimentResult } from '../api/types'
import { AppRoutes } from '../App'
import { TarangProvider } from '../context/TarangContext'
import { buildSyntheticScenario } from '../fixtures/syntheticDev'

const SAMPLE_EXPERIMENT: ExperimentResult = {
  id: 'E2',
  name: 'Vibration Missing',
  seeds: 5,
  rows: [
    {
      method: 'B1 Single-Modality',
      macro_f1: { mean: 0.58, std: 0.04 },
      pr_auc: { mean: 0.62, std: 0.03 },
      ece: { mean: 0.19, std: 0.02 },
      brier: { mean: 0.24, std: 0.02 },
      coverage: { mean: 1.0, std: 0.0 },
      selective_risk: { mean: 0.42, std: 0.04 },
      retention: { mean: 0.63, std: 0.04 },
    },
    {
      method: 'proposed',
      macro_f1: { mean: 0.91, std: 0.02 },
      pr_auc: { mean: 0.94, std: 0.01 },
      ece: { mean: 0.03, std: 0.01 },
      brier: { mean: 0.07, std: 0.01 },
      coverage: { mean: 0.88, std: 0.02 },
      selective_risk: { mean: 0.04, std: 0.01 },
      retention: { mean: 0.95, std: 0.02 },
    },
  ],
  risk_coverage: [
    {
      method: 'proposed',
      points: [
        [0.5, 0.01],
        [0.88, 0.04],
      ],
    },
  ],
  config_hash: 'sha256:8f3a91c',
  created_at: '2026-12-01T10:00:00Z',
}

describe('SignalsFusion, FailureLab & ResearchBench', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  it('renders Signals & Fusion with MTConnect Context, Negotiation Map, Ghost Channel & Spectrum tab', () => {
    const bundle = buildSyntheticScenario('failed')
    render(
      <TarangProvider
        initialFrame={bundle.frame}
        initialHistory={bundle.history}
        initialRecovery={bundle.recovery}
        initialMode="ws_connected"
        disableNetworkEffects
      >
        <MemoryRouter initialEntries={['/signals']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    expect(screen.getByText('Modality Negotiation Map')).toBeTruthy()
    expect(screen.getByText('Ghost Channel')).toBeTruthy()
    expect(
      screen.getByText(/Awaiting physical sensor restoration/i),
    ).toBeTruthy()
    expect(screen.getByText(/Context Stream \(Not a physical sensor\)/i)).toBeTruthy()
    expect(screen.getAllByText('Sensor health').length).toBeGreaterThanOrEqual(3)
    expect(screen.queryByText('Reliability Score')).toBeNull()
    expect(screen.getAllByLabelText('Sensor health tooltip').length).toBeGreaterThanOrEqual(3)

    fireEvent.click(screen.getByRole('button', { name: 'spectrum' }))
    expect(screen.getByLabelText('Vibration spectrum chart')).toBeTruthy()
  })

  it('enforces Failure Lab MTConnect exclusion, flex-wrap pills, legend above ticks, and API wiring', async () => {
    const bundle = buildSyntheticScenario('normal')
    let faultActive = false
    const degradedModalities = bundle.frame.modalities.map((m) =>
      m.modality === 'acoustic'
        ? {
            ...m,
            availability: 'degraded' as const,
            reliability: 0.08,
            weight: 0.0,
            failure_type: 'noise' as const,
            recovery_phase: 'failed' as const,
            provenance: 'inferred' as const,
          }
        : m,
    )

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/failures') && init?.method === 'POST') {
        faultActive = true
        return new Response(
          JSON.stringify({ fault_id: 'fault-123', modalities: degradedModalities }),
          { status: 200 },
        )
      }
      if (url.includes('/api/failures/fault-123') && init?.method === 'DELETE') {
        faultActive = false
        return new Response(null, { status: 204 })
      }
      if (url.endsWith('/api/sensors/health')) {
        return new Response(
          JSON.stringify(faultActive ? degradedModalities : bundle.frame.modalities),
          { status: 200 },
        )
      }
      if (url.endsWith('/api/trust/latest')) {
        return new Response(JSON.stringify(bundle.frame.trust), { status: 200 })
      }
      if (url.endsWith('/api/recovery/status')) {
        return new Response(
          JSON.stringify([
            {
              modality: 'acoustic',
              recovery_phase: faultActive ? 'failed' : 'healthy',
              stability_score: faultActive ? 0.1 : 1.0,
              checks: { continuity: true },
              ghost_error: 0.012,
              latency_ms: faultActive ? null : 2450.5,
            },
          ]),
          { status: 200 },
        )
      }
      if (url.endsWith('/api/events')) {
        return new Response('[]', { status: 200 })
      }
      return new Response('{}', { status: 200 })
    })
    vi.stubGlobal('fetch', fetchMock)

    render(
      <TarangProvider
        initialFrame={bundle.frame}
        initialHistory={bundle.history}
        initialRecovery={bundle.recovery}
        initialMode="ws_connected"
        initialSynthetic={false}
        disableNetworkEffects
      >
        <MemoryRouter initialEntries={['/failures']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    const targetGroup = document.getElementById('targetModalityGroup')
    expect(targetGroup).toBeTruthy()
    expect(targetGroup!.className).toContain('flex-wrap')
    expect(within(targetGroup!).getByRole('radio', { name: 'Vibration' })).toBeTruthy()
    expect(within(targetGroup!).getByRole('radio', { name: 'Acoustic' })).toBeTruthy()
    expect(within(targetGroup!).getByRole('radio', { name: 'Power' })).toBeTruthy()
    expect(within(targetGroup!).queryByRole('radio', { name: /MTConnect/i })).toBeNull()
    expect(
      screen.getByText('MTConnect provides contextual machine metadata, not a physical sensor signal.'),
    ).toBeTruthy()
    expect(screen.getByText('Recovery Handshake Protocol')).toBeTruthy()
    const sensorHealthList = screen.getByRole('list', { name: /Sensor health status rows/i })
    expect(within(sensorHealthList).queryByText('Ghost Inferred')).toBeNull()

    expect(screen.getAllByText(/Precomputed scenarios generated by the real fault injector/i).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByRole('button', { name: /Acoustic Noise/i })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Run' }))
    await waitFor(() => {
      expect(screen.getByText('fault-123')).toBeTruthy()
      expect(
        within(screen.getByRole('list', { name: /Sensor health status rows/i })).getByText(
          'Ghost Inferred',
        ),
      ).toBeTruthy()
    })
    expect(
      fetchMock.mock.calls.some(([input]) => String(input).includes('/api/whatif/run')),
    ).toBe(false)

    fireEvent.click(screen.getByRole('button', { name: 'Clear' }))
    await waitFor(() => {
      expect(screen.getByText(/Cleared fault fault-123/i)).toBeTruthy()
      expect(screen.getByTestId('recovery-latency-readout').textContent).toBe('2450.5 ms')
      expect(
        within(screen.getByRole('list', { name: /Sensor health status rows/i })).queryByText(
          'Ghost Inferred',
        ),
      ).toBeNull()
    })
  })

  it('renders Research Bench strictly from GET /api/experiments with all 8 columns and honest calibration slot', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input)
        if (url.endsWith('/api/experiments') || url.includes('/api/experiments/E2')) {
          return new Response(JSON.stringify(url.endsWith('/api/experiments') ? [SAMPLE_EXPERIMENT] : SAMPLE_EXPERIMENT), {
            status: 200,
          })
        }
        return new Response('[]', { status: 200 })
      }),
    )

    render(
      <TarangProvider initialFrame={null} initialMode="ws_connected" disableNetworkEffects>
        <MemoryRouter initialEntries={['/bench']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    await waitFor(() => {
      expect(screen.getByText(/Experiment E2 Results — Vibration Missing/i)).toBeTruthy()
    })

    const headers = screen.getAllByRole('columnheader').map((h) => h.textContent)
    expect(headers).toEqual([
      'Method',
      'Macro-F1 (↑)',
      'PR-AUC (↑)',
      'ECE (↓)',
      'Brier (↓)',
      'Coverage (↑)',
      'Selective Risk (↓)',
      'Retention (↑)',
    ])
    expect(screen.getAllByText('TARANG (Proposed)').length).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText(/sha256:8f3a91c/).length).toBeGreaterThanOrEqual(1)
    expect(
      screen.getByText(/Binned reliability curve omitted until experiment artifacts expose/i),
    ).toBeTruthy()
  })

  it('renders explicit Research Bench empty, 404/501, and error states without fabricating results', async () => {
    for (const resp of [
      () => new Response('[]', { status: 200 }),
      () => new Response('Not Found', { status: 404, statusText: 'Not Found' }),
      () => new Response('Not Implemented', { status: 501, statusText: 'Not Implemented' }),
    ]) {
      vi.stubGlobal('fetch', vi.fn(async () => resp()))
      render(
        <TarangProvider initialFrame={null} initialMode="ws_connected" disableNetworkEffects>
          <MemoryRouter initialEntries={['/bench']}>
            <AppRoutes />
          </MemoryRouter>
        </TarangProvider>,
      )

      await waitFor(() => {
        expect(screen.getByText(/No stored experiment results yet/i)).toBeTruthy()
      })
      cleanup()
    }

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('Server error', { status: 500, statusText: 'Internal Server Error' })),
    )

    render(
      <TarangProvider initialFrame={null} initialMode="ws_connected" disableNetworkEffects>
        <MemoryRouter initialEntries={['/bench']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    await waitFor(() => {
      expect(screen.getByText(/Stored Experiment Artifacts Unavailable/i)).toBeTruthy()
    })
  })
})
