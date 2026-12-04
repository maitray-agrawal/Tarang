import { useCallback, useEffect, useRef, useState } from 'react'
import {
  getEvents,
  getHealth,
  getMachines,
  getRecoveryStatus,
  getReplayCurrent,
  getRuns,
  getSensorsHealth,
  getTrustLatest,
  getWebSocketUrl,
  type ReplayRunSummary,
} from '../api/client'
import type {
  HealthResponse,
  MachineInfo,
  ModalityStatus,
  RecoveryStatusItem,
  StreamFrame,
  SystemEvent,
} from '../api/types'
import type { CommandScenario } from '../fixtures/syntheticDev'

export type StreamFrameWithMeta = StreamFrame & {
  synthetic_dev?: boolean
}

export type StreamConnectionMode =
  | 'loading'
  | 'ws_connected'
  | 'polling_fallback'
  | 'disconnected'
  | 'empty'

export interface UseStreamOptions {
  initialFrame?: StreamFrame | null
  initialHistory?: StreamFrame[]
  initialRecovery?: RecoveryStatusItem[]
  initialMode?: StreamConnectionMode
  initialSynthetic?: boolean
  initialError?: string | null
  disableNetworkEffects?: boolean
}

export function useStream({
  initialFrame,
  initialHistory,
  initialRecovery,
  initialMode = 'loading',
  initialSynthetic = false,
  initialError = null,
  disableNetworkEffects = false,
}: UseStreamOptions = {}) {
  const fixtureEnabled =
    (import.meta.env.DEV || import.meta.env.VITE_USE_FIXTURES === '1') &&
    import.meta.env.VITE_USE_FIXTURES === '1'
  const [connectionMode, setConnectionMode] = useState<StreamConnectionMode>(initialMode)
  const [isSyntheticDev, setIsSyntheticDev] = useState<boolean>(initialSynthetic)
  const [dataOrigin, setDataOrigin] = useState<StreamFrame['data_origin'] | 'synthetic_dev'>(
    initialSynthetic && fixtureEnabled
      ? 'synthetic_dev'
      : (initialFrame?.data_origin ?? 'replay'),
  )
  const [apiError, setApiError] = useState<string | null>(initialError)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [machines, setMachines] = useState<MachineInfo[]>([])
  const [runs, setRuns] = useState<ReplayRunSummary[]>([])
  const [selectedRunId, setSelectedRunId] = useState<string>('')
  const [currentFrame, setCurrentFrame] = useState<StreamFrame | null>(
    initialFrame === undefined ? null : initialFrame,
  )
  const [frameHistory, setFrameHistory] = useState<StreamFrame[]>(
    initialHistory ?? (initialFrame ? [initialFrame] : []),
  )
  const [events, setEvents] = useState<SystemEvent[]>(initialFrame?.events ?? [])
  const [recoveryStatus, setRecoveryStatus] = useState<RecoveryStatusItem[]>(
    initialRecovery ?? [],
  )
  const [syntheticScenario, setSyntheticScenarioState] =
    useState<CommandScenario>('normal')
  const [connectAttempt, setConnectAttempt] = useState<number>(0)
  const [isWakingUp, setIsWakingUp] = useState<boolean>(false)
  const [wsReconnectAttempt, setWsReconnectAttempt] = useState<number>(0)
  const [measuredFps, setMeasuredFps] = useState<number>(0)
  const [isBrowserOnline, setIsBrowserOnline] = useState<boolean>(() =>
    typeof navigator === 'undefined' ? true : navigator.onLine !== false,
  )

  const currentFrameRef = useRef<StreamFrame | null>(currentFrame)
  const recoverySupportedRef = useRef<boolean>(true)
  const pausedGuardRef = useRef<boolean>(false)
  const frameArrivalsRef = useRef<Array<{ seq: number; tMs: number }>>([])
  useEffect(() => {
    currentFrameRef.current = currentFrame
  }, [currentFrame])

  const resetFpsWindow = useCallback(() => {
    frameArrivalsRef.current = []
    setMeasuredFps(0)
  }, [])

  const setPausedGuard = useCallback((paused: boolean) => {
    pausedGuardRef.current = paused
    if (paused) {
      frameArrivalsRef.current = []
      setMeasuredFps(0)
    }
  }, [])

  const recordFrameArrival = useCallback((seq: number, isPausedFrame: boolean) => {
    if (isPausedFrame || pausedGuardRef.current) {
      setMeasuredFps(0)
      return
    }
    const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const history = frameArrivalsRef.current
    const prev = history[history.length - 1]
    if (prev && prev.seq === seq) return
    if (prev && seq < prev.seq) {
      // Reset measurement window across loop wrap / seek backwards so jump does not skew FPS.
      frameArrivalsRef.current = [{ seq, tMs: now }]
      setMeasuredFps(0)
      return
    }
    const next = [...history.slice(-9), { seq, tMs: now }]
    frameArrivalsRef.current = next
    if (next.length >= 2) {
      const spanS = (next[next.length - 1].tMs - next[0].tMs) / 1000
      if (spanS > 0.02) {
        setMeasuredFps(Number(((next.length - 1) / spanS).toFixed(1)))
      }
    }
  }, [])

  const loadFallbackScenario = useCallback(
    (scenario: CommandScenario, reason: string) => {
      if (import.meta.env.DEV || import.meta.env.VITE_USE_FIXTURES === '1') {
        void import('../dev/fixtures').then((devMod) => {
          const fixtureFlag = devMod.isFixtureModeEnabled()
          const bundle = devMod.buildDevFixtureScenario(scenario)
          const rawFrame = fixtureFlag
            ? bundle.frame
            : {
                ...bundle.frame,
                data_origin: 'replay' as const,
                trust: { ...bundle.frame.trust, data_origin: 'replay' as const },
              }
          const rawHistory = fixtureFlag
            ? bundle.history
            : bundle.history.map((f) => ({
                ...f,
                data_origin: 'replay' as const,
                trust: { ...f.trust, data_origin: 'replay' as const },
              }))
          setIsSyntheticDev(true)
          setDataOrigin(fixtureFlag ? 'synthetic_dev' : 'replay')
          setConnectionMode('disconnected')
          setApiError(reason)
          setMachines(devMod.DEV_MACHINES)
          setRuns(devMod.DEV_RUNS)
          setSelectedRunId(devMod.DEV_RUNS[0].run_id)
          setCurrentFrame(rawFrame as unknown as StreamFrame)
          setFrameHistory(rawHistory as unknown as StreamFrame[])
          setEvents(rawFrame.events)
          setRecoveryStatus(bundle.recovery)
        })
        return
      }
      setIsSyntheticDev(false)
      setConnectionMode('disconnected')
      setApiError(reason)
      setCurrentFrame(null)
    },
    [],
  )

  const setSyntheticScenario = useCallback(
    (scenario: CommandScenario) => {
      setSyntheticScenarioState(scenario)
      if (isSyntheticDev && (import.meta.env.DEV || import.meta.env.VITE_USE_FIXTURES === '1')) {
        void import('../dev/fixtures').then((devMod) => {
          const fixtureFlag = devMod.isFixtureModeEnabled()
          const bundle = devMod.buildDevFixtureScenario(scenario)
          const rawFrame = fixtureFlag
            ? bundle.frame
            : {
                ...bundle.frame,
                data_origin: 'replay' as const,
                trust: { ...bundle.frame.trust, data_origin: 'replay' as const },
              }
          const rawHistory = fixtureFlag
            ? bundle.history
            : bundle.history.map((f) => ({
                ...f,
                data_origin: 'replay' as const,
                trust: { ...f.trust, data_origin: 'replay' as const },
              }))
          setDataOrigin(fixtureFlag ? 'synthetic_dev' : 'replay')
          setCurrentFrame(rawFrame as unknown as StreamFrame)
          setFrameHistory(rawHistory as unknown as StreamFrame[])
          setEvents(rawFrame.events)
          setRecoveryStatus(bundle.recovery)
        })
      }
    },
    [isSyntheticDev],
  )

  const pollSnapshot = useCallback(async () => {
    const [atomicFrame, trust, sensors, eventList, recovery] = await Promise.all([
      getReplayCurrent().catch(() => null),
      getTrustLatest(),
      getSensorsHealth(),
      getEvents(50).catch(() => [] as SystemEvent[]),
      recoverySupportedRef.current
        ? getRecoveryStatus().catch(() => {
            recoverySupportedRef.current = false
            return [] as RecoveryStatusItem[]
          })
        : Promise.resolve([] as RecoveryStatusItem[]),
    ])
    const prev = currentFrameRef.current
    const safeRecovery = Array.isArray(recovery) ? recovery : []
    if (
      atomicFrame &&
      typeof atomicFrame.seq === 'number' &&
      atomicFrame.trust &&
      Array.isArray(atomicFrame.modalities)
    ) {
      if (pausedGuardRef.current && prev && atomicFrame.seq !== prev.seq) {
        return
      }
      setIsSyntheticDev(false)
      setDataOrigin(atomicFrame.data_origin)
      setApiError(null)
      setCurrentFrame(atomicFrame)
      setFrameHistory((h) => {
        const last = h[h.length - 1]
        if (last && last.seq === atomicFrame.seq) {
          return [...h.slice(0, -1), atomicFrame]
        }
        return [...h.slice(-29), atomicFrame]
      })
      if (atomicFrame.events?.length) setEvents(atomicFrame.events)
      if (safeRecovery.length > 0) setRecoveryStatus(safeRecovery)
      return
    }

    const safeSensors = Array.isArray(sensors) ? sensors : (prev?.modalities ?? [])
    const safeEvents = Array.isArray(eventList) ? eventList : (prev?.events ?? [])
    const synthesizedFromApi: StreamFrameWithMeta = {
      seq: prev ? prev.seq : 0,
      ts: prev?.ts ?? '2026-12-02T00:00:00+00:00',
      run_id: prev?.run_id || selectedRunId || 'api-poll',
      window_id: prev?.window_id || 'latest',
      source: trust.data_origin,
      data_origin: trust.data_origin,
      synthetic_dev: (prev as StreamFrameWithMeta | null)?.synthetic_dev,
      machine: prev?.machine ?? {
        id: 'CNC MILL / VM20i',
        spindle_rpm: 0,
        feed_mm_min: 0,
        tool: 'Unknown',
      },
      modalities: safeSensors,
      trust,
      signals: prev?.signals ?? {},
      ghost: prev?.ghost ?? null,
      events: safeEvents,
    }
    setIsSyntheticDev(false)
    setDataOrigin(trust.data_origin)
    setApiError(null)
    setCurrentFrame(synthesizedFromApi)
    setFrameHistory((h) => {
      const last = h[h.length - 1]
      if (last && last.seq === synthesizedFromApi.seq) {
        return [...h.slice(0, -1), synthesizedFromApi]
      }
      return [...h.slice(-29), synthesizedFromApi]
    })
    if (safeEvents.length > 0) setEvents(safeEvents)
    if (safeRecovery.length > 0) setRecoveryStatus(safeRecovery)
  }, [selectedRunId])

  const refreshTelemetry = useCallback(async (): Promise<ModalityStatus[] | null> => {
    try {
      const atomicFrame = await getReplayCurrent().catch(() => null)
      if (
        atomicFrame &&
        typeof atomicFrame.seq === 'number' &&
        atomicFrame.trust &&
        Array.isArray(atomicFrame.modalities)
      ) {
        const recovery = recoverySupportedRef.current
          ? await getRecoveryStatus().catch(() => {
              recoverySupportedRef.current = false
              return null
            })
          : null
        setIsSyntheticDev(false)
        setDataOrigin(atomicFrame.data_origin)
        setCurrentFrame(atomicFrame)
        setFrameHistory((h) => {
          const last = h[h.length - 1]
          if (last && last.seq === atomicFrame.seq) {
            return [...h.slice(0, -1), atomicFrame]
          }
          return [...h.slice(-29), atomicFrame]
        })
        if (atomicFrame.events?.length) setEvents(atomicFrame.events)
        if (Array.isArray(recovery) && recovery.length > 0) setRecoveryStatus(recovery)
        return atomicFrame.modalities
      }

      const sensors = await getSensorsHealth()
      const safeSensors = Array.isArray(sensors) ? sensors : null
      const [trust, eventList, recovery] = await Promise.all([
        getTrustLatest().catch(() => null),
        getEvents(50).catch(() => null),
        recoverySupportedRef.current
          ? getRecoveryStatus().catch(() => {
              recoverySupportedRef.current = false
              return null
            })
          : Promise.resolve(null),
      ])
      setCurrentFrame((prev) => {
        if (!prev) return prev
        const nextModalities =
          safeSensors && safeSensors.length > 0 ? safeSensors : prev.modalities
        const physicalObs = nextModalities.filter(
          (m) => m.modality !== 'mtconnect' && m.availability !== 'missing',
        ).length
        const baseTrust = trust && typeof trust.abstained === 'boolean' ? trust : prev.trust
        return {
          ...prev,
          modalities: nextModalities,
          trust: {
            ...baseTrust,
            observed_count:
              safeSensors && safeSensors.length > 0 ? physicalObs : baseTrust.observed_count,
          },
        }
      })
      if (Array.isArray(eventList) && eventList.length > 0) setEvents(eventList)
      if (Array.isArray(recovery) && recovery.length > 0) setRecoveryStatus(recovery)
      return safeSensors
    } catch {
      return null
    }
  }, [])

  useEffect(() => {
    if (typeof window === 'undefined') return
    const handleOnline = () => setIsBrowserOnline(true)
    const handleOffline = () => setIsBrowserOnline(false)
    window.addEventListener('online', handleOnline)
    window.addEventListener('offline', handleOffline)
    return () => {
      window.removeEventListener('online', handleOnline)
      window.removeEventListener('offline', handleOffline)
    }
  }, [])

  useEffect(() => {
    if (disableNetworkEffects) return

    let disposed = false
    let ws: WebSocket | null = null
    let pingTimer: number | null = null
    let pollTimer: number | null = null
    let reconnectTimer: number | null = null
    let wakeUpTimer: number | null = null
    let reconnectDelayMs = 2000

    const clearTimers = () => {
      if (pingTimer !== null) {
        window.clearInterval(pingTimer)
        pingTimer = null
      }
      if (pollTimer !== null) {
        window.clearInterval(pollTimer)
        pollTimer = null
      }
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer)
        reconnectTimer = null
      }
      if (wakeUpTimer !== null) {
        window.clearTimeout(wakeUpTimer)
        wakeUpTimer = null
      }
    }

    const startPollingFallback = (reason?: string) => {
      if (disposed || pollTimer !== null) return
      setConnectionMode('polling_fallback')
      if (reason) setApiError(reason)

      const runPoll = async () => {
        if (disposed) return
        try {
          await pollSnapshot()
          if (!disposed) setConnectionMode('polling_fallback')
        } catch (err) {
          if (!disposed) {
            const msg =
              err instanceof Error ? err.message : 'Backend telemetry polling failed'
            loadFallbackScenario(syntheticScenario, msg)
          }
        }
      }

      void runPoll()
      pollTimer = window.setInterval(() => {
        void runPoll()
      }, 2000)
    }

    const openWebSocket = () => {
      if (disposed || typeof WebSocket === 'undefined') {
        startPollingFallback('WebSocket unavailable in current environment')
        return
      }
      try {
        ws = new WebSocket(getWebSocketUrl('/ws/stream'))
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'WebSocket open failed'
        startPollingFallback(msg)
        return
      }

      ws.onopen = () => {
        if (disposed) return
        reconnectDelayMs = 2000
        setWsReconnectAttempt(0)
        if (pollTimer !== null) {
          window.clearInterval(pollTimer)
          pollTimer = null
        }
        setConnectionMode('ws_connected')
        setIsSyntheticDev(false)
        setApiError(null)
        pingTimer = window.setInterval(() => {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ op: 'ping' }))
          }
        }, 15000)
      }

      ws.onmessage = (event) => {
        if (disposed) return
        try {
          const frame = JSON.parse(String(event.data)) as StreamFrame
          if (!frame || !frame.trust || !Array.isArray(frame.modalities)) return
          const prev = currentFrameRef.current
          // Ignore delayed in-flight WS ticks while paused unless seq matches frozen frame.
          if (pausedGuardRef.current && prev && frame.seq !== prev.seq) {
            return
          }
          recordFrameArrival(frame.seq, Boolean(frame.replay_paused))
          setIsSyntheticDev(false)
          setDataOrigin(frame.data_origin)
          setApiError(null)
          setConnectionMode('ws_connected')
          setCurrentFrame(frame)
          setSelectedRunId((cur) => (cur ? cur : frame.run_id))
          setFrameHistory((h) => {
            const last = h[h.length - 1]
            if (last && last.seq === frame.seq) {
              return [...h.slice(0, -1), frame]
            }
            return [...h.slice(-29), frame]
          })
          if (frame.events?.length) setEvents(frame.events)
        } catch {
          // Ignore malformed WS payloads safely
        }
      }

      ws.onerror = () => {
        if (disposed) return
        startPollingFallback('WebSocket disconnected — polling /api/trust/latest every 2s')
      }

      ws.onclose = () => {
        if (disposed) return
        if (pingTimer !== null) {
          window.clearInterval(pingTimer)
          pingTimer = null
        }
        startPollingFallback('WebSocket closed — polling /api/trust/latest every 2s')
        if (!disposed) {
          setWsReconnectAttempt((n) => n + 1)
          const wait = reconnectDelayMs
          reconnectDelayMs = Math.min(reconnectDelayMs * 2, 15000)
          reconnectTimer = window.setTimeout(openWebSocket, wait)
        }
      }
    }

    const bootstrap = async () => {
      wakeUpTimer = window.setTimeout(() => {
        if (!disposed) setIsWakingUp(true)
      }, 1800)

      if ((import.meta.env.DEV || import.meta.env.VITE_USE_FIXTURES === '1') && import.meta.env.VITE_USE_FIXTURES === '1') {
        try {
          const healthRes = await getHealth()
          if (disposed) return
          setHealth(healthRes)
        } catch (err) {
          if (disposed) return
          if (wakeUpTimer !== null) {
            window.clearTimeout(wakeUpTimer)
            wakeUpTimer = null
          }
          setIsWakingUp(false)
          const msg =
            err instanceof Error
              ? err.message
              : 'VITE_USE_FIXTURES=1 active (API unavailable)'
          loadFallbackScenario(syntheticScenario, msg)
          return
        }
      }

      setConnectionMode('loading')
      try {
        const [healthRes, machineList, runList] = await Promise.all([
          getHealth(),
          getMachines().catch(() => [] as MachineInfo[]),
          getRuns().catch(() => [] as ReplayRunSummary[]),
        ])
        if (disposed) return
        if (wakeUpTimer !== null) {
          window.clearTimeout(wakeUpTimer)
          wakeUpTimer = null
        }
        setIsWakingUp(false)
        setHealth(healthRes)
        setMachines(machineList)
        setRuns(runList)
        if (runList.length > 0) {
          const preferredRun =
            runList.find((r) => r.run_id === 'dataset16') ?? runList[0]
          setSelectedRunId((cur) => cur || preferredRun.run_id)
        } else {
          try {
            await pollSnapshot()
          } catch {
            setConnectionMode('empty')
            setCurrentFrame(null)
            return
          }
        }
        openWebSocket()
      } catch (err) {
        if (disposed) return
        if (wakeUpTimer !== null) {
          window.clearTimeout(wakeUpTimer)
          wakeUpTimer = null
        }
        setIsWakingUp(false)
        const msg =
          err instanceof Error ? err.message : 'Unable to reach TARANG backend API'
        loadFallbackScenario(syntheticScenario, msg)
      }
    }

    void bootstrap()

    return () => {
      disposed = true
      clearTimers()
      if (ws) {
        ws.onopen = null
        ws.onmessage = null
        ws.onerror = null
        ws.onclose = null
        ws.close()
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connectAttempt, disableNetworkEffects])

  const retryConnection = useCallback(() => {
    setConnectAttempt((n) => n + 1)
  }, [])

  return {
    connectionMode,
    isLoading: connectionMode === 'loading',
    isWakingUp,
    isBrowserOnline,
    wsReconnectAttempt,
    measuredFps,
    isSyntheticDev,
    dataOrigin,
    apiError,
    health,
    machines,
    runs,
    selectedRunId,
    setSelectedRunId,
    currentFrame,
    frameHistory,
    events,
    recoveryStatus,
    setRecoveryStatus,
    syntheticScenario,
    setSyntheticScenario,
    refreshTelemetry,
    retryConnection,
    setPausedGuard,
    resetFpsWindow,
  }
}
