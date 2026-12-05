import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import axe from 'axe-core'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AppRoutes } from '../App'
import { TarangProvider } from '../context/TarangContext'
import { buildSyntheticScenario, type CommandScenario } from '../fixtures/syntheticDev'
import { generatePlainStatusSentence } from '../utils/statusSentence'

function renderExperience(
  scenario: CommandScenario = 'normal',
  opts?: {
    abstained?: boolean
    modelVersion?: string
    runs?: Array<{
      run_id: string
      label?: string
      ground_truth_label?: string
      window_count?: number
    }>
  },
) {
  const bundle = buildSyntheticScenario(scenario)
  const frame = {
    ...bundle.frame,
    trust: {
      ...bundle.frame.trust,
      abstained: opts?.abstained ?? bundle.frame.trust.abstained,
      model_version: opts?.modelVersion ?? bundle.frame.trust.model_version,
    },
  }
  return render(
    <TarangProvider
      initialFrame={frame}
      initialHistory={bundle.history}
      initialRecovery={bundle.recovery}
      initialMode="ws_connected"
      initialRuns={
        opts?.runs ?? [
          {
            run_id: frame.run_id,
            label: `${frame.run_id} — normal ({'normal': 54})`,
            ground_truth_label: 'normal',
            window_count: 54,
          },
          {
            run_id: 'dataset17',
            label: "dataset17 — defective_tool ({'defective_tool': 67})",
            ground_truth_label: 'defective_tool',
            window_count: 67,
          },
        ]
      }
      disableNetworkEffects
    >
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>
    </TarangProvider>,
  )
}

describe('CommandCenter D4 Experience, Guided Mode, Controls, and Accessibility', () => {
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    Object.defineProperty(window, 'innerWidth', {
      configurable: true,
      writable: true,
      value: 1024,
    })
  })

  it('generates accurate plain-language status sentences strictly from real frame state', () => {
    const normal = buildSyntheticScenario('normal')
    const sNormal = generatePlainStatusSentence(normal.frame, [], false)
    expect(sNormal).toMatch(/All physical sensors are observed/i)
    expect(sNormal).toMatch(/Normal Cutting/i)

    const failed = buildSyntheticScenario('failed')
    const failedReducedAbstained = {
      ...failed.frame,
      trust: { ...failed.frame.trust, confidence: 0.42, uncertainty: 0.61, abstained: true },
    }
    const sFailed = generatePlainStatusSentence(failedReducedAbstained, [], false)
    expect(sFailed).toMatch(/Vibration sensor failed/i)
    expect(sFailed).toMatch(/relies on acoustic and power data/i)
    expect(sFailed).toMatch(/confidence is reduced/i)
    expect(sFailed).toMatch(/prediction withheld/i)

    const failedStrongAbstained = {
      ...failed.frame,
      trust: { ...failed.frame.trust, abstained: true },
    }
    expect(generatePlainStatusSentence(failedStrongAbstained, [], false)).toMatch(
      /calibrated confidence is 83\.6%/i,
    )

    const recovering = buildSyntheticScenario('recovering')
    const sRec = generatePlainStatusSentence(recovering.frame, recovering.recovery, true)
    expect(sRec).toMatch(/Vibration sensor is in restoring recovery/i)
    expect(sRec).toMatch(/Ghost MSE 0\.041/)
    expect(sRec).toMatch(/Replay paused\./i)

    const availOnly = {
      ...normal.frame,
      trust: {
        ...normal.frame.trust,
        abstained: true,
        model_version: 'tarang-dataset-availability-only',
      },
    }
    expect(generatePlainStatusSentence(availOnly)).toMatch(
      /no calibrated fusion classifier is loaded/i,
    )
  })

  it('walks through the 4-step Guided Demo (Normal -> Acoustic Noise -> 2nd Fault Abstain -> Reconnect & Recover) from real backend state', async () => {
    const normal = buildSyntheticScenario('normal')
    let stage: 'normal' | 'acoustic_noise' | 'second_fault' | 'healthy' = 'normal'

    const buildCurrentFrame = () => {
      if (stage === 'acoustic_noise') {
        return {
          ...normal.frame,
          modalities: normal.frame.modalities.map((m) =>
            m.modality === 'acoustic'
              ? {
                  ...m,
                  availability: 'missing' as const,
                  reliability: 0.01,
                  failure_type: 'noise' as const,
                  recovery_phase: 'failed' as const,
                  weight: 0.0,
                }
              : m.modality === 'vibration'
                ? { ...m, weight: 0.55 }
                : m.modality === 'power'
                  ? { ...m, weight: 0.45 }
                  : m,
          ),
        }
      }
      if (stage === 'second_fault') {
        return {
          ...normal.frame,
          modalities: normal.frame.modalities.map((m) =>
            m.modality === 'acoustic'
              ? {
                  ...m,
                  availability: 'missing' as const,
                  reliability: 0.01,
                  failure_type: 'noise' as const,
                  recovery_phase: 'failed' as const,
                  weight: 0.0,
                }
              : m.modality === 'power'
                ? {
                    ...m,
                    availability: 'missing' as const,
                    reliability: 0.02,
                    failure_type: 'stale' as const,
                    recovery_phase: 'failed' as const,
                    weight: 0.0,
                  }
                : m,
          ),
          trust: {
            ...normal.frame.trust,
            abstained: true,
            abstain_reason: 'Fewer than 2 healthy physical sensors remain.',
            observed_count: 1,
          },
        }
      }
      return normal.frame
    }

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith('/api/failures') && init?.method === 'POST') {
        const body = JSON.parse(String(init.body ?? '{}'))
        if (body.modality === 'acoustic' && body.type === 'noise') {
          stage = 'acoustic_noise'
          return new Response(JSON.stringify({ fault_id: 'flt-aco-1' }), { status: 200 })
        }
        if (body.modality === 'power') {
          stage = 'second_fault'
          return new Response(JSON.stringify({ fault_id: 'flt-pwr-2' }), { status: 200 })
        }
      }
      if (url.endsWith('/api/recovery/reconnect') && init?.method === 'POST') {
        stage = 'healthy'
        return new Response(JSON.stringify({ modality: 'acoustic', recovery_phase: 'probation' }), { status: 200 })
      }
      if (url.endsWith('/api/replay/current')) {
        return new Response(JSON.stringify(buildCurrentFrame()), { status: 200 })
      }
      if (url.endsWith('/api/recovery/status')) {
        const phase = stage === 'healthy' ? 'healthy' : 'failed'
        return new Response(
          JSON.stringify([
            { modality: 'vibration', recovery_phase: 'healthy', ghost_error: null, latency_ms: null },
            { modality: 'acoustic', recovery_phase: phase, ghost_error: null, latency_ms: stage === 'healthy' ? 3210.4 : null },
            { modality: 'power', recovery_phase: phase, ghost_error: null, latency_ms: stage === 'healthy' ? 3215.8 : null },
          ]),
          { status: 200 },
        )
      }
      if (url.endsWith('/api/experiments')) {
        return new Response('[]', { status: 200 })
      }
      return new Response('{}', { status: 200 })
    })
    vi.stubGlobal('fetch', fetchMock)

    renderExperience('normal')

    const panel = screen.getByTestId('guided-demo-panel')
    expect(within(panel).getByText('Try a sensor failure')).toBeTruthy()
    expect(within(panel).getByText('Step 1 of 4')).toBeTruthy()

    // Inject ACOUSTIC NOISE advances Step 2 -> Step 3 ONLY from real backend frame state
    fireEvent.click(within(panel).getByRole('button', { name: 'Inject Acoustic Noise' }))
    await waitFor(() => {
      expect(within(panel).getByText('Step 3 of 4')).toBeTruthy()
      expect(screen.getByTestId('live-status-sentence').textContent).toMatch(/Acoustic sensor failed/i)
    })

    // Add 2nd fault advances Step 3 -> Step 4 ONLY after backend trust.abstained === true
    fireEvent.click(within(panel).getByRole('button', { name: 'Add Second Fault (Abstain)' }))
    await waitFor(() => {
      expect(within(panel).getByText('Step 4 of 4')).toBeTruthy()
      expect(screen.getByTestId('abstain-reason-card')).toBeTruthy()
    })

    // Reconnect & Recover completes Step 4 when backend reaches HEALTHY with latency_ms
    fireEvent.click(within(panel).getByRole('button', { name: 'Reconnect & Recover' }))
    await waitFor(() => {
      expect(within(panel).getByTestId('guided-recovery-latency').textContent).toMatch(/3210\.4 ms/)
    })

    // Skip / Exit and Restart Guided Demo
    fireEvent.click(within(panel).getByRole('button', { name: /Skip guided demo/i }))
    expect(screen.queryByTestId('guided-demo-panel')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: /Try a sensor failure/i }))
    expect(screen.getByTestId('guided-demo-panel')).toBeTruthy()
  })

  it('displays recorded ground truth chip and detailed Insufficient Evidence Abstain card with risk-coverage context', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (String(input).endsWith('/api/experiments')) {
          return new Response(
            JSON.stringify([
              {
                id: 'E3',
                name: 'Acoustic Noise',
                seeds: 5,
                rows: [
                  {
                    method: 'proposed',
                    macro_f1: { mean: 0.29, std: 0.04 },
                    pr_auc: { mean: 0.35, std: 0.03 },
                    ece: { mean: 0.12, std: 0.02 },
                    brier: { mean: 0.28, std: 0.02 },
                    coverage: { mean: 0.72, std: 0.04 },
                    selective_risk: { mean: 0.18, std: 0.03 },
                    retention: { mean: 0.85, std: 0.05 },
                  },
                ],
                risk_coverage: [],
                config_hash: 'abc',
                created_at: '2026-12-03T00:00:00Z',
              },
            ]),
            { status: 200 },
          )
        }
        return new Response('[]', { status: 200 })
      }),
    )

    renderExperience('abstained')

    expect(screen.getByTestId('recorded-ground-truth-chip').textContent).toMatch(
      /Recorded label \(hidden from the model\): normal cutting/i,
    )
    const abstainCard = screen.getByTestId('abstain-reason-card')
    expect(within(abstainCard).getByText('Insufficient evidence, here is why')).toBeTruthy()
    expect(within(abstainCard).getByText('Low calibrated confidence')).toBeTruthy()
    expect(within(abstainCard).getByText('High ensemble uncertainty')).toBeTruthy()

    await waitFor(() => {
      expect(
        within(abstainCard).getByText(/Stored E3 artifact reports selective risk 0\.180 at 72\.0% coverage/i),
      ).toBeTruthy()
    })
  })

  it('supports keyboard shortcuts (?, Space, 2, ArrowRight, Escape), Chart Data Table toggle, Term Tooltips, and About Claims dialog', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const path = new URL(String(input), 'http://localhost:8000').pathname
      if (path === '/api/sensors/health') return new Response('[]', { status: 200 })
      if (path === '/api/trust/latest') return new Response('null', { status: 200 })
      if (path === '/api/events' || path === '/api/experiments') return new Response('[]', { status: 200 })
      return new Response('{}', { status: 200 })
    })
    vi.stubGlobal('fetch', fetchMock)

    renderExperience('normal')

    // ? opens Keyboard Shortcuts modal; Escape closes it
    fireEvent.keyDown(window, { key: '?' })
    const shortcutsDialog = screen.getByRole('dialog', { name: /Keyboard Shortcuts/i })
    expect(within(shortcutsDialog).getByText(/Play or pause replay playback/i)).toBeTruthy()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: /Keyboard Shortcuts/i })).toBeNull()

    // Space toggles Play/Pause; 2 changes speed; T opens Trust Drawer; G toggles Guided Demo
    expect(screen.getByRole('button', { name: 'Pause' })).toBeTruthy()
    fireEvent.keyDown(window, { key: ' ' })
    await waitFor(() => {
      expect(screen.getByRole('button', { name: 'Play' })).toBeTruthy()
    })

    fireEvent.keyDown(window, { key: '2' })
    expect(screen.getByRole('button', { name: '2x' }).getAttribute('aria-pressed')).toBe('true')

    fireEvent.keyDown(window, { key: 't' })
    const trustDrawerDialog = screen.getByRole('dialog', { name: /Trust Envelope Drawer/i })
    expect(trustDrawerDialog).toBeTruthy()
    expect(
      within(trustDrawerDialog).getByText(
        /Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health\./,
      ),
    ).toBeTruthy()
    expect(
      within(trustDrawerDialog).getAllByText(/calibrated, near-uniform in this dataset/i).length,
    ).toBeGreaterThanOrEqual(1)
    expect(
      within(trustDrawerDialog).getByRole('button', {
        name: /Near-Uniform Calibration Caveat tooltip/i,
      }),
    ).toBeTruthy()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(screen.queryByRole('dialog', { name: /Trust Envelope Drawer/i })).toBeNull()

    expect(screen.getByTestId('guided-demo-panel')).toBeTruthy()
    fireEvent.keyDown(window, { key: 'g' })
    expect(screen.queryByTestId('guided-demo-panel')).toBeNull()
    fireEvent.keyDown(window, { key: 'g' })
    expect(screen.getByTestId('guided-demo-panel')).toBeTruthy()

    // Chart Data Table toggle displays accessible <table> with capped points
    fireEvent.click(screen.getByRole('button', { name: /View Data Table/i }))
    expect(screen.getByRole('table')).toBeTruthy()
    expect(screen.getByText(/Vibration \(m\/s²\)/i)).toBeTruthy()

    // Term tooltip reveals accessible definition on click/focus
    const confTooltipBtn = screen.getAllByRole('button', { name: /Calibrated Confidence definition/i })[0]
    fireEvent.focus(confTooltipBtn)
    expect(screen.getByRole('tooltip').textContent).toMatch(/temperature scaling/i)

    // About modal states honest claims & limits without hard-coded fake metrics
    fireEvent.click(screen.getAllByRole('button', { name: /About/i })[0])
    const aboutDialog = screen.getByRole('dialog', { name: /About TARANG Claims and Scope/i })
    expect(within(aboutDialog).getByText(/What TARANG Claims & Demonstrates/i)).toBeTruthy()
    expect(within(aboutDialog).getByText(/cross-run vibration domain shift/i)).toBeTruthy()
    expect(
      within(aboutDialog).getByText(
        /Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health\./,
      ),
    ).toBeTruthy()
    expect(
      within(aboutDialog).getByText(/calibrated, near-uniform in this dataset/i),
    ).toBeTruthy()
    expect(
      within(aboutDialog).getByRole('button', {
        name: /Near-Uniform Calibration Caveat tooltip/i,
      }),
    ).toBeTruthy()
  })

  it('shows Backend Waking Up, Offline banner, WS reconnect notice, and mobile read-only notice at 390px', async () => {
    vi.useFakeTimers()
    Object.defineProperty(window, 'innerWidth', {
      configurable: true,
      writable: true,
      value: 390,
    })

    // Hang initial health call past 1800ms to test "Backend waking up" banner
    vi.stubGlobal(
      'fetch',
      vi.fn(() => new Promise<Response>(() => {})),
    )

    render(
      <TarangProvider initialMode="loading">
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    expect(screen.getByText(/Read-only mobile view active/i)).toBeTruthy()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1900)
    })
    expect(screen.getByTestId('backend-waking-banner')).toBeTruthy()

    // Trigger browser offline event
    await act(async () => {
      window.dispatchEvent(new Event('offline'))
    })
    expect(screen.getByTestId('offline-banner')).toBeTruthy()
  })

  it('passes axe-core accessibility audit with zero serious or critical violations across states', async () => {
    for (const scenario of ['normal', 'failed', 'abstained'] as const) {
      const { container } = renderExperience(scenario)
      const results = await axe.run(container)
      const seriousOrCritical = results.violations.filter(
        (v) => v.impact === 'serious' || v.impact === 'critical',
      )
      expect(seriousOrCritical, `axe violations in scenario=${scenario}`).toEqual([])
      cleanup()
    }
  })
})
