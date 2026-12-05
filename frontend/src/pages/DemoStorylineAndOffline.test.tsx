import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AppRoutes } from '../App'
import type { ExperimentResult } from '../api/types'
import { TarangProvider } from '../context/TarangContext'
import { buildSyntheticScenario } from '../fixtures/syntheticDev'
import type { RecordedDemoBundle } from '../hooks/useStream'

function buildTestRecordingBundle(): RecordedDemoBundle {
  const normal = buildSyntheticScenario('normal').frame
  const failed = buildSyntheticScenario('failed').frame
  const abstained = buildSyntheticScenario('abstained').frame
  const recovering = buildSyntheticScenario('recovering').frame
  return {
    recording: true,
    label: 'Recorded demo session (offline)',
    recorded_at: '2026-12-04T18:47:00Z',
    run_id: 'dataset3',
    machines: [normal.machine],
    runs: [
      {
        run_id: 'dataset3',
        label: 'dataset3 — defective_tool',
        ground_truth_label: 'defective_tool',
        window_count: 4,
      },
    ],
    experiments: [],
    frames: [
      { ...normal, seq: 0, run_id: 'dataset3', next_hop_s: 0.5, recording: true, story_stage: 'normal' },
      { ...failed, seq: 1, run_id: 'dataset3', next_hop_s: 0.5, recording: true, story_stage: 'acoustic_noise' },
      { ...abstained, seq: 2, run_id: 'dataset3', next_hop_s: 0.5, recording: true, story_stage: 'abstain_second_fault' },
      { ...recovering, seq: 3, run_id: 'dataset3', next_hop_s: 0.5, recording: true, story_stage: 'recovery' },
    ],
  }
}

describe('D4-FRONTEND-CORE Offline Recording, Research Bench Splits, and Guided State Gates', () => {
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('switches to "Recorded demo session (offline)" after 10s when backend is unreachable and replays real recorded frames', async () => {
    vi.useFakeTimers()
    const rawJson = JSON.stringify(buildTestRecordingBundle())

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/demo-recording.json')) {
        return new Response(rawJson, { status: 200 })
      }
      throw new TypeError('Failed to fetch')
    })
    vi.stubGlobal('fetch', fetchMock)

    render(
      <TarangProvider>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    // Still waking up at 2s before the 10s fallback threshold
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000)
    })
    expect(screen.getByTestId('backend-waking-banner')).toBeTruthy()

    // Past 10s -> switches to Recorded demo session (offline), never presenting as LIVE
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8100)
      for (let i = 0; i < 6; i += 1) {
        await Promise.resolve()
      }
    })

    expect(screen.getByTestId('offline-recording-banner')).toBeTruthy()
    const badge = screen.getByTestId('stream-origin-badge')
    expect(badge.textContent).toContain('Recorded demo session (offline)')
    expect(screen.queryByText('LIVE')).toBeNull()
    expect(screen.getByTestId('replay-frame-counter').textContent).toMatch(/Frame [01]\/3/)
  })

  it('automatically leaves offline recording and restores live data when a sleeping backend wakes up after 40s', async () => {
    vi.useFakeTimers()
    const rawJson = JSON.stringify(buildTestRecordingBundle())
    const liveFrame = buildSyntheticScenario('normal').frame
    let backendAwake = false

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.endsWith('/demo-recording.json')) {
        return new Response(rawJson, { status: 200 })
      }
      if (!backendAwake) {
        throw new TypeError('Failed to fetch')
      }
      if (url.includes('/health')) {
        return new Response(
          JSON.stringify({ status: 'ok', version: '0.1.0', model_loaded: true }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url.includes('/api/machines')) {
        return new Response(JSON.stringify([liveFrame.machine]), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      if (url.includes('/api/runs')) {
        return new Response(
          JSON.stringify([
            {
              run_id: 'dataset16',
              label: 'dataset16 — normal',
              ground_truth_label: 'normal',
              window_count: 81,
            },
          ]),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url.includes('/api/replay/current')) {
        return new Response(
          JSON.stringify({ ...liveFrame, seq: 7, run_id: 'dataset16', data_origin: 'replay' }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        )
      }
      if (url.includes('/api/trust/latest')) {
        return new Response(JSON.stringify(liveFrame.trust), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      if (url.includes('/api/sensors/health')) {
        return new Response(JSON.stringify(liveFrame.modalities), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        })
      }
      return new Response('[]', {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    })
    vi.stubGlobal('fetch', fetchMock)

    render(
      <TarangProvider>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    // Shows waking-up banner before 10s
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2200)
    })
    expect(screen.getByTestId('backend-waking-banner')).toBeTruthy()

    // Falls back to Recorded demo session (offline) after 10s while backend sleeps
    await act(async () => {
      await vi.advanceTimersByTimeAsync(8200)
      for (let i = 0; i < 6; i += 1) {
        await Promise.resolve()
      }
    })
    expect(screen.getByTestId('offline-recording-banner')).toBeTruthy()

    // Simulate backend container starting 40s after frontend load
    backendAwake = true
    await act(async () => {
      await vi.advanceTimersByTimeAsync(30500)
      for (let i = 0; i < 10; i += 1) {
        await Promise.resolve()
      }
    })

    expect(screen.queryByTestId('offline-recording-banner')).toBeNull()
    expect(screen.getByTestId('stream-origin-badge').textContent).not.toContain('offline')
  })

  it('renders Research Bench E1-E7, DEV/Test/LORO tabs, 95% CIs, Random Null badges, Risk-Coverage vs Random, and honest split empty states', async () => {
    const devExperiments: ExperimentResult[] = [
      {
        id: 'E1',
        name: 'Clean multi-modal operation (DEV)',
        seeds: 5,
        rows: [
          {
            method: 'B4_mask_aware',
            macro_f1: { mean: 0.429, std: 0.031 },
            pr_auc: { mean: 0.451, std: 0.022 },
            ece: { mean: 0.145, std: 0.019 },
            brier: { mean: 0.688, std: 0.015 },
            coverage: { mean: 1.0, std: 0.0 },
            selective_risk: { mean: 0.571, std: 0.031 },
            retention: { mean: 1.0, std: 0.0 },
          },
          {
            method: 'TARANG',
            macro_f1: { mean: 0.448, std: 0.028 },
            pr_auc: { mean: 0.462, std: 0.025 },
            ece: { mean: 0.059, std: 0.011 },
            brier: { mean: 0.641, std: 0.012 },
            coverage: { mean: 0.91, std: 0.02 },
            selective_risk: { mean: 0.492, std: 0.029 },
            retention: { mean: 1.0, std: 0.0 },
          },
          {
            method: 'UniformRandomNull',
            macro_f1: { mean: 0.332, std: 0.018 },
            pr_auc: { mean: 0.383, std: 0.0 },
            ece: { mean: 0.052, std: 0.0 },
            brier: { mean: 0.667, std: 0.0 },
            coverage: { mean: 1.0, std: 0.0 },
            selective_risk: { mean: 0.667, std: 0.018 },
            retention: { mean: 1.0, std: 0.0 },
          },
        ],
        risk_coverage: [
          { method: 'TARANG', points: [[0.5, 0.41], [0.91, 0.492]] },
          { method: 'UniformRandomNull', points: [[0.5, 0.667], [1.0, 0.667]] },
        ],
        config_hash: '681844e57e2bbae0',
        created_at: '2026-12-04T13:36:47Z',
      },
      {
        id: 'E3',
        name: 'Acoustic noise degradation (DEV)',
        seeds: 5,
        rows: [
          {
            method: 'TARANG',
            macro_f1: { mean: 0.365, std: 0.021 },
            pr_auc: { mean: 0.412, std: 0.019 },
            ece: { mean: 0.091, std: 0.014 },
            brier: { mean: 0.675, std: 0.011 },
            coverage: { mean: 0.85, std: 0.03 },
            selective_risk: { mean: 0.512, std: 0.025 },
            retention: { mean: 0.81, std: 0.04 },
          },
        ],
        risk_coverage: [],
        config_hash: '681844e57e2bbae0',
        created_at: '2026-12-04T13:36:47Z',
      },
    ]

    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).endsWith('/api/experiments')) {
          return new Response(JSON.stringify(devExperiments), { status: 200 })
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
      expect(screen.getByText(/Experiment E1 Results/i)).toBeTruthy()
    })

    // Random Null row & 95% CI rendered from API stats
    expect(screen.getByText('Random Null')).toBeTruthy()
    expect(screen.getAllByText(/95% CI \[/).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText(/UniformRandomNull \(Random Abstention\)/)).toBeTruthy()
    expect(screen.getByLabelText('Calibration Error comparison diagram')).toBeTruthy()
    expect(
      screen.getByText(
        /Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health\./,
      ),
    ).toBeTruthy()
    expect(
      screen.getAllByRole('button', { name: /Near-Uniform Calibration Caveat tooltip/i }).length,
    ).toBeGreaterThanOrEqual(1)
    expect(screen.getAllByText(/681844e57e2bbae0/).length).toBeGreaterThanOrEqual(1)

    // Switch between E1 and E3
    fireEvent.click(screen.getByRole('tab', { name: /E3 · Acoustic noise/i }))
    expect(screen.getByText(/Experiment E3 Results/i)).toBeTruthy()

    // Test (Frozen) and LORO tabs show honest empty state rather than fabricating data
    fireEvent.click(screen.getByRole('tab', { name: /Test \(Frozen\)/i }))
    expect(
      within(screen.getByTestId('bench-split-empty')).getByText(/after FREEZE-GATE approval/i),
    ).toBeTruthy()

    fireEvent.click(screen.getByRole('tab', { name: /Leave-One-Run-Out/i }))
    expect(
      within(screen.getByTestId('bench-split-empty')).getByText(
        /No stored leave-one-run-out results/i,
      ),
    ).toBeTruthy()
  })

  it('fails gracefully without crashing when /demo-recording.json contains corrupt/incomplete frames', async () => {
    vi.useFakeTimers()
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).includes('/demo-recording.json')) {
          return new Response(
            JSON.stringify({
              recording: true,
              frames: [{ seq: 0, run_id: 'dataset3' }],
            }),
            { status: 200 },
          )
        }
        throw new Error('backend unreachable')
      }),
    )

    render(
      <TarangProvider>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    await act(async () => {
      await vi.advanceTimersByTimeAsync(10_500)
      for (let i = 0; i < 6; i += 1) {
        await Promise.resolve()
      }
    })

    // Corrupt offline frame rejected rather than crashing CommandCenter
    expect(screen.queryByText(/Recorded demo session \(offline\)/i)).toBeNull()
  })
})
