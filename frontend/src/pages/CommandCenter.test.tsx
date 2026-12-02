import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AppRoutes } from '../App'
import { TarangProvider, type ConnectionMode } from '../context/TarangContext'
import { buildSyntheticScenario, type CommandScenario } from '../fixtures/syntheticDev'

function renderScenario(
  scenario: CommandScenario,
  opts?: {
    mode?: ConnectionMode
    isSynthetic?: boolean
    error?: string | null
  },
) {
  const bundle = buildSyntheticScenario(scenario)
  return render(
    <TarangProvider
      initialFrame={bundle.frame}
      initialHistory={bundle.history}
      initialRecovery={bundle.recovery}
      initialMode={opts?.mode ?? 'ws_connected'}
      initialSynthetic={opts?.isSynthetic ?? false}
      initialError={opts?.error ?? null}
      disableNetworkEffects
    >
      <MemoryRouter initialEntries={['/']}>
        <AppRoutes />
      </MemoryRouter>
    </TarangProvider>,
  )
}

describe('CommandCenter & TrustDrawer', () => {
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('renders Normal state with REPLAY badge, REPLAY LOG, Observed split, and zero Live telemetry labels', () => {
    renderScenario('normal')

    expect(screen.getByTestId('stream-origin-badge').textContent).toContain('REPLAY')
    expect(screen.getByText('REPLAY LOG')).toBeTruthy()
    expect(screen.getAllByText(/Normal Cutting/).length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText(/Observed: 3/)).toBeTruthy()
    expect(screen.getByText(/Inferred: 0/)).toBeTruthy()
    expect(screen.queryByText(/Live physical telemetry/i)).toBeNull()
    expect(screen.queryByText('LIVE LOG')).toBeNull()
  })

  it('renders One Modality Failed state with Ghost Channel Inferred badge and Replay diagnostics copy', () => {
    renderScenario('failed')

    expect(
      screen.getByText(/ONE MODALITY FAILED — Ghost Channel Inferred \(vibration\)/i),
    ).toBeTruthy()
    expect(
      screen.getByText(/Replay physical telemetry channel validation & fault diagnostics/i),
    ).toBeTruthy()
    expect(screen.getByText(/Ghost Inferred/)).toBeTruthy()
    expect(screen.queryByText(/Live physical telemetry/i)).toBeNull()
  })

  it('renders Abstained state with explicit abstain_reason and responsive flex/list Sensor Health (no table)', () => {
    const { container } = renderScenario('abstained')

    expect(screen.getByText(/ABSTAINED — Insufficient Evidence/i)).toBeTruthy()
    expect(
      screen.getAllByText(/Confidence 41\.8% < 65\.0% threshold/i).length,
    ).toBeGreaterThanOrEqual(1)
    expect(container.querySelector('table')).toBeNull()
    expect(
      screen.getByRole('list', { name: /Sensor health status rows/i }),
    ).toBeTruthy()
  })

  it('renders Recovering state with handshake banner and Ghost MSE cross-check', () => {
    renderScenario('recovering')

    expect(
      screen.getByText(/RECOVERY HANDSHAKE ACTIVE — VIBRATION \(RESTORING\)/i),
    ).toBeTruthy()
    expect(screen.getByText(/Ghost MSE: 0\.041/)).toBeTruthy()
  })

  it('keeps Confidence and Ensemble Uncertainty separate and opens scrollable Trust Envelope Drawer', () => {
    renderScenario('failed')

    expect(screen.getByText('Calibrated Confidence')).toBeTruthy()
    expect(screen.getByText('Ensemble Uncertainty')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: /Inspect Envelope/i }))
    const dialog = screen.getByRole('dialog', { name: /Trust Envelope Drawer/i })
    expect(dialog).toBeTruthy()

    const scrollBody = screen.getByTestId('trust-drawer-scroll-body')
    expect(scrollBody.className).toContain('overflow-y-auto')

    expect(within(dialog).getByText(/Class Probabilities/i)).toBeTruthy()
    expect(within(dialog).getByText(/Inferred \(Ghost Channel\)/i)).toBeTruthy()
    expect(within(dialog).getByText(/Context \(Not a physical sensor\)/i)).toBeTruthy()
    expect(within(dialog).getAllByText(/synthetic_dev-r07-w0132/).length).toBeGreaterThanOrEqual(1)
  })

  it('renders loading, empty, and disconnected synthetic_dev fallback states cleanly', () => {
    render(
      <TarangProvider initialFrame={null} initialMode="loading" disableNetworkEffects>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )
    expect(screen.getByTestId('command-center-loading')).toBeTruthy()
    cleanup()

    render(
      <TarangProvider initialFrame={null} initialMode="empty" disableNetworkEffects>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )
    expect(screen.getByText(/No Active Replay Window/i)).toBeTruthy()
    cleanup()

    renderScenario('normal', {
      mode: 'disconnected',
      isSynthetic: true,
      error: 'Connection refused on http://localhost:8000',
    })
    expect(screen.getByText('SYNTHETIC_DEV FIXTURE')).toBeTruthy()
    expect(
      screen.getAllByText(/Connection refused on http:\/\/localhost:8000/).length,
    ).toBeGreaterThanOrEqual(1)
  })

  it('falls back to 2-second polling of /api/trust/latest when WebSocket disconnects', async () => {
    vi.useFakeTimers()
    const normal = buildSyntheticScenario('normal').frame

    class FailingWebSocket {
      onopen: (() => void) | null = null
      onmessage: ((e: MessageEvent) => void) | null = null
      onerror: (() => void) | null = null
      onclose: (() => void) | null = null
      constructor() {
        setTimeout(() => {
          this.onerror?.()
          this.onclose?.()
        }, 10)
      }
      send() {}
      close() {}
    }

    vi.stubGlobal('WebSocket', FailingWebSocket)

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const path = new URL(String(input)).pathname
      if (path === '/health') {
        return new Response(
          JSON.stringify({ status: 'ok', version: '0.1.0', model_loaded: true }),
          { status: 200 },
        )
      }
      if (path === '/api/machines') {
        return new Response(JSON.stringify([normal.machine]), { status: 200 })
      }
      if (path === '/api/runs') {
        return new Response(JSON.stringify([{ run_id: 'r07', label: 'Run r07' }]), {
          status: 200,
        })
      }
      if (path === '/api/trust/latest') {
        return new Response(JSON.stringify(normal.trust), { status: 200 })
      }
      if (path === '/api/sensors/health') {
        return new Response(JSON.stringify(normal.modalities), { status: 200 })
      }
      if (path === '/api/events') {
        return new Response(JSON.stringify(normal.events), { status: 200 })
      }
      if (path === '/api/recovery/status') {
        return new Response(JSON.stringify([]), { status: 200 })
      }
      return new Response('{}', { status: 200 })
    })
    vi.stubGlobal('fetch', fetchMock)

    render(
      <TarangProvider>
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    await act(async () => {
      await Promise.resolve()
      await vi.advanceTimersByTimeAsync(50)
    })

    const trustCallsInitial = fetchMock.mock.calls.filter(([u]) =>
      String(u).endsWith('/api/trust/latest'),
    ).length
    expect(trustCallsInitial).toBeGreaterThanOrEqual(1)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2100)
    })

    const trustCallsAfter2s = fetchMock.mock.calls.filter(([u]) =>
      String(u).endsWith('/api/trust/latest'),
    ).length
    expect(trustCallsAfter2s).toBeGreaterThan(trustCallsInitial)
  })

  it('uses backend frame synthetic_dev flag for red DEV DATA badge and hides class predictions when model_version is tarang-dataset-availability-only', () => {
    const normal = buildSyntheticScenario('normal').frame
    const availabilityFrame = {
      ...normal,
      data_origin: 'replay' as const,
      synthetic_dev: true,
      trust: {
        ...normal.trust,
        state: 'defective_tool' as const,
        confidence: 0.45,
        uncertainty: 0.9,
        abstained: true,
        abstain_reason: 'Availability-only baseline active.',
        model_version: 'tarang-dataset-availability-only',
        probs: { normal: 0.2, abnormal: 0.35, defective_tool: 0.45 },
      },
    }

    render(
      <TarangProvider
        initialFrame={availabilityFrame}
        initialHistory={[]}
        initialMode="ws_connected"
        initialSynthetic={false}
        disableNetworkEffects
      >
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    const badge = screen.getByTestId('stream-origin-badge')
    expect(badge.textContent).toContain('DEV DATA')
    expect(badge.className).toContain('#D64545')

    expect(
      screen.getByText('ABSTAINED — Insufficient evidence: no calibrated model yet'),
    ).toBeTruthy()
    expect(
      screen.getAllByText('Insufficient evidence: no calibrated model yet').length,
    ).toBeGreaterThanOrEqual(2)
    expect(screen.queryByText('Defective Tool')).toBeNull()
    expect(screen.queryByText('Abnormal Behavior')).toBeNull()
    expect(screen.queryByText('Normal Cutting')).toBeNull()
    expect(screen.queryByText('45.0%')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: /Inspect Envelope/i }))
    const dialog = screen.getByRole('dialog', { name: /Trust Envelope Drawer/i })
    expect(
      within(dialog).getByText(/class prediction probabilities are withheld/i),
    ).toBeTruthy()
    expect(within(dialog).queryByText('Defective Tool')).toBeNull()
    expect(within(dialog).queryByText('45.0%')).toBeNull()
  })
})
