import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AppRoutes } from '../App'
import type { StreamFrame } from '../api/types'
import { TarangProvider } from '../context/TarangContext'
import { buildSyntheticScenario, SYNTHETIC_DEV_RUNS } from '../fixtures/syntheticDev'

interface MockWsInstance {
  url: string
  readyState: number
  onopen: ((ev: Event) => void) | null
  onmessage: ((ev: MessageEvent<string>) => void) | null
  onerror: ((ev: Event) => void) | null
  onclose: ((ev: CloseEvent) => void) | null
  close: ReturnType<typeof vi.fn>
}

function makeFrame(
  seq: number,
  opts?: {
    runId?: string
    sourceTStartS?: number
    nextHopS?: number | null
    replaySpeed?: number
    replayPaused?: boolean
    replayLoop?: boolean
    tsIso?: string
  },
): StreamFrame {
  const base = buildSyntheticScenario('normal').frame
  const tStart = opts?.sourceTStartS ?? seq * 0.5
  return {
    ...base,
    run_id: opts?.runId ?? SYNTHETIC_DEV_RUNS[0].run_id,
    seq,
    ts: opts?.tsIso ?? new Date(Date.UTC(2026, 11, 2, 0, 0, Math.floor(tStart), (tStart % 1) * 1000)).toISOString(),
    window_id: `imi_vm20i__r07__w${String(seq).padStart(5, '0')}`,
    source_t_start_s: tStart,
    source_t_end_s: tStart + 1.0,
    next_hop_s: opts?.nextHopS === undefined ? 0.5 : opts.nextHopS,
    replay_speed: opts?.replaySpeed ?? 1.0,
    replay_paused: opts?.replayPaused ?? false,
    replay_loop: opts?.replayLoop ?? true,
  }
}

function installMockNetwork(initialFrame: StreamFrame) {
  let activeFrame = initialFrame
  const wsInstances: MockWsInstance[] = []
  const speedCalls: number[] = []
  const startCalls: Array<{ run_id?: string; speed?: number; loop?: boolean }> = []
  const loopCalls: boolean[] = []
  const seekCalls: number[] = []

  class MockWebSocket {
    static OPEN = 1
    static CLOSED = 3
    url: string
    readyState = 1
    onopen: ((ev: Event) => void) | null = null
    onmessage: ((ev: MessageEvent<string>) => void) | null = null
    onerror: ((ev: Event) => void) | null = null
    onclose: ((ev: CloseEvent) => void) | null = null
    close = vi.fn(() => {
      this.readyState = 3
    })

    constructor(url: string) {
      this.url = url
      wsInstances.push(this)
      setTimeout(() => {
        this.onopen?.(new Event('open'))
      }, 0)
    }
  }

  vi.stubGlobal('WebSocket', MockWebSocket as unknown as typeof WebSocket)

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const rawUrl = typeof input === 'string' ? input : input.toString()
    const path = new URL(rawUrl, 'http://localhost').pathname
    const bodyText = typeof init?.body === 'string' ? init.body : undefined
    const payload = bodyText ? JSON.parse(bodyText) : undefined

    let resData: unknown = {}
    if (path === '/health') {
      resData = { status: 'ok', version: '0.1.0', replay_source: 'dataset', tarang_env: 'test' }
    } else if (path === '/api/machines') {
      resData = [initialFrame.machine]
    } else if (path === '/api/runs') {
      resData = [{ ...SYNTHETIC_DEV_RUNS[0], run_id: activeFrame.run_id, window_count: 10 }]
    } else if (path === '/api/replay/current') {
      resData = activeFrame
    } else if (path === '/api/trust/latest') {
      resData = activeFrame.trust
    } else if (path === '/api/sensors/health') {
      resData = activeFrame.modalities
    } else if (path === '/api/fusion/weights') {
      resData = {
        weights: Object.fromEntries(activeFrame.modalities.map((m) => [m.modality, m.weight])),
        history: [],
      }
    } else if (path === '/api/recovery/status') {
      resData = []
    } else if (path === '/api/events') {
      resData = activeFrame.events
    } else if (path === '/api/replay/start') {
      startCalls.push(payload ?? {})
      activeFrame = makeFrame(0, {
        runId: payload?.run_id ?? activeFrame.run_id,
        replaySpeed: payload?.speed ?? 1,
        replayLoop: payload?.loop ?? true,
        replayPaused: false,
      })
      resData = { status: 'started', run_id: activeFrame.run_id, seq: 0, speed: activeFrame.replay_speed, data_origin: 'replay' }
    } else if (path === '/api/replay/speed') {
      speedCalls.push(Number(payload?.speed ?? 1))
      activeFrame = { ...activeFrame, replay_speed: Number(payload?.speed ?? 1) }
      resData = { speed: activeFrame.replay_speed, seq: activeFrame.seq, interval_seconds: 0.5 / (activeFrame.replay_speed ?? 1) }
    } else if (path === '/api/replay/loop') {
      const nextLoop = Boolean(payload?.loop)
      loopCalls.push(nextLoop)
      activeFrame = { ...activeFrame, replay_loop: nextLoop }
      resData = { loop: nextLoop, seq: activeFrame.seq }
    } else if (path === '/api/replay/pause') {
      activeFrame = { ...activeFrame, replay_paused: true }
      resData = { paused: true, seq: activeFrame.seq }
    } else if (path === '/api/replay/resume') {
      activeFrame = { ...activeFrame, replay_paused: false }
      resData = { paused: false, seq: activeFrame.seq }
    } else if (path === '/api/replay/seek') {
      const seq = Number(payload?.seq ?? 0)
      seekCalls.push(seq)
      activeFrame = makeFrame(seq, {
        runId: activeFrame.run_id,
        sourceTStartS: seq * 0.5,
        replaySpeed: activeFrame.replay_speed ?? 1,
        replayLoop: activeFrame.replay_loop ?? true,
        replayPaused: activeFrame.replay_paused ?? false,
      })
      resData = { seq, window_id: activeFrame.window_id }
    }

    return new Response(JSON.stringify(resData), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  })

  vi.stubGlobal('fetch', fetchMock)

  return {
    wsInstances,
    speedCalls,
    startCalls,
    loopCalls,
    seekCalls,
    setActiveFrame: (next: StreamFrame) => {
      activeFrame = next
    },
    pushWsFrame: (next: StreamFrame) => {
      activeFrame = next
      const latestWs = wsInstances[wsInstances.length - 1]
      latestWs?.onmessage?.(new MessageEvent('message', { data: JSON.stringify(next) }))
    },
  }
}

describe('Replay timing, FPS, Pause/Restart, Loop, Irregular Gaps, and Atomic Seek', () => {
  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('tracks live FPS across 1x/2x/4x without resetting seq, freezes on Pause, and cleans timers on unmount', async () => {
    vi.useFakeTimers()
    const frame0 = makeFrame(0, { sourceTStartS: 0.0 })
    const mock = installMockNetwork(frame0)

    const { unmount } = render(
      <TarangProvider initialFrame={frame0} initialHistory={[frame0]} initialMode="ws_connected">
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    // Flush WS onopen + initial hydration timers without infinite recursion
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50)
    })

    // Stream 1x frames separated by 500ms (~2.0 FPS)
    await act(async () => {
      mock.pushWsFrame(makeFrame(1, { sourceTStartS: 0.5, replaySpeed: 1 }))
      await vi.advanceTimersByTimeAsync(500)
      mock.pushWsFrame(makeFrame(2, { sourceTStartS: 1.0, replaySpeed: 1 }))
      await vi.advanceTimersByTimeAsync(500)
      mock.pushWsFrame(makeFrame(3, { sourceTStartS: 1.5, replaySpeed: 1 }))
    })

    expect(screen.getByTestId('replay-frame-counter').textContent).toContain('Frame 3/')
    const fps1x = Number.parseFloat(screen.getByTestId('replay-fps-readout').textContent ?? '0')
    expect(fps1x).toBeGreaterThanOrEqual(1.8)
    expect(fps1x).toBeLessThanOrEqual(2.2)

    // Clicking 2x must call /api/replay/speed without restarting at frame 0
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: '2x' }))
      await Promise.resolve()
    })
    expect(mock.speedCalls).toContain(2)
    expect(mock.startCalls).toHaveLength(0)
    expect(screen.getByTestId('replay-frame-counter').textContent).toContain('Frame 3/')

    // Stream 4x cadence (~125ms -> ~8.0 FPS) after clicking 4x
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: '4x' }))
      await vi.advanceTimersByTimeAsync(125)
      mock.pushWsFrame(makeFrame(4, { sourceTStartS: 2.0, replaySpeed: 4 }))
      await vi.advanceTimersByTimeAsync(125)
      mock.pushWsFrame(makeFrame(5, { sourceTStartS: 2.5, replaySpeed: 4 }))
      await vi.advanceTimersByTimeAsync(125)
      mock.pushWsFrame(makeFrame(6, { sourceTStartS: 3.0, replaySpeed: 4 }))
    })

    const fps4x = Number.parseFloat(screen.getByTestId('replay-fps-readout').textContent ?? '0')
    expect(fps4x).toBeGreaterThan(fps1x)

    // Pause drops measured FPS to 0.0, freezes elapsed time, and drops delayed WS frames
    const elapsedBeforePause = screen.getByTestId('replay-elapsed-time').textContent
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Pause' }))
      await Promise.resolve()
    })
    expect(screen.getByTestId('replay-fps-readout').textContent).toBe('0.0 FPS')

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000)
      mock.pushWsFrame(makeFrame(7, { sourceTStartS: 3.5, replaySpeed: 4 }))
    })
    expect(screen.getByTestId('replay-frame-counter').textContent).toContain('Frame 6/')
    expect(screen.getByTestId('replay-elapsed-time').textContent).toBe(elapsedBeforePause)

    // Clean unmount closes active WebSocket without errors
    unmount()
    expect(mock.wsInstances.some((ws) => ws.close.mock.calls.length > 0)).toBe(true)
  })

  it('displays irregular source gap chip, End of Run on Loop Off, Restart reset to 0, and atomic Seek', async () => {
    const frame0 = makeFrame(0, { sourceTStartS: 0.0 })
    const mock = installMockNetwork(frame0)

    render(
      <TarangProvider initialFrame={frame0} initialHistory={[frame0]} initialMode="ws_connected">
        <MemoryRouter initialEntries={['/']}>
          <AppRoutes />
        </MemoryRouter>
      </TarangProvider>,
    )

    await waitFor(() => {
      expect(mock.wsInstances.length).toBeGreaterThanOrEqual(1)
    })

    // Emit irregular gap frame (0.5s -> 4.0s hop: 3.5s interval = 3.0s missing gap beyond 0.5s hop)
    await act(async () => {
      mock.pushWsFrame(makeFrame(1, { sourceTStartS: 0.5, nextHopS: 3.5 }))
    })
    expect(screen.getByTestId('replay-gap-badge').textContent).toContain('Gap +3.0s')
    await act(async () => {
      mock.pushWsFrame(makeFrame(2, { sourceTStartS: 4.0, nextHopS: 0.5 }))
    })
    expect(screen.getByTestId('replay-gap-badge').textContent).toContain('Gap +3.0s')
    expect(screen.getByTestId('replay-source-timestamp').textContent).toContain('Source')
    expect(screen.getByTestId('replay-elapsed-time').textContent).toContain('Elapsed:')

    // Toggle Loop Off -> badge reflects Loop: Off; reaching final frame shows End of Run
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /Loop/i }))
    })
    await waitFor(() => {
      expect(screen.getByTestId('replay-loop-indicator').textContent).toBe('Loop: Off')
    })

    await act(async () => {
      mock.pushWsFrame(
        makeFrame(9, {
          sourceTStartS: 8.0,
          nextHopS: null,
          replayPaused: true,
          replayLoop: false,
        }),
      )
    })
    expect(screen.getByTestId('replay-ended-badge').textContent).toBe('End of Run')

    // Atomic Seek scrubber updates to seq=4
    const slider = screen.getByRole('slider')
    await act(async () => {
      fireEvent.change(slider, { target: { value: '4' } })
    })
    await waitFor(() => {
      expect(mock.seekCalls).toContain(4)
      expect(screen.getByTestId('replay-frame-counter').textContent).toContain('Frame 4/')
    })

    // Restart returns to seq 0 and resets elapsed timer to 00:00
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /Restart/i }))
    })
    await waitFor(() => {
      expect(mock.startCalls.length).toBeGreaterThanOrEqual(1)
      expect(screen.getByTestId('replay-frame-counter').textContent).toContain('Frame 0/')
      expect(screen.getByTestId('replay-elapsed-time').textContent).toContain('Elapsed: 00:00')
    })
  })
})
