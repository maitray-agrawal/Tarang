import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react'
import {
  getEvents,
  getHealth,
  getMachines,
  getRecoveryStatus,
  getRuns,
  getSensorsHealth,
  getTrustLatest,
  getWebSocketUrl,
  pauseReplay,
  reconnect,
  resumeReplay,
  seekReplay,
  startReplay,
  type ReplayRunSummary,
} from '../api/client'
import type {
  HealthResponse,
  MachineInfo,
  Modality,
  RecoveryStatusItem,
  StreamFrame,
  SystemEvent,
} from '../api/types'
import {
  buildSyntheticScenario,
  SYNTHETIC_DEV_MACHINES,
  SYNTHETIC_DEV_RUNS,
  type CommandScenario,
} from '../fixtures/syntheticDev'

export type ConnectionMode =
  | 'loading'
  | 'ws_connected'
  | 'polling_fallback'
  | 'disconnected'
  | 'empty'

export interface TarangContextValue {
  connectionMode: ConnectionMode
  isLoading: boolean
  isSyntheticDev: boolean
  apiError: string | null
  health: HealthResponse | null
  machines: MachineInfo[]
  runs: ReplayRunSummary[]
  selectedRunId: string
  setSelectedRunId: (runId: string) => void
  currentFrame: StreamFrame | null
  frameHistory: StreamFrame[]
  events: SystemEvent[]
  recoveryStatus: RecoveryStatusItem[]
  syntheticScenario: CommandScenario
  setSyntheticScenario: (scenario: CommandScenario) => void
  isPaused: boolean
  togglePauseReplay: () => Promise<void>
  restartReplay: () => Promise<void>
  seekToSeq: (seq: number) => Promise<void>
  triggerReconnect: (modality: Modality) => Promise<void>
  retryConnection: () => void
  isDrawerOpen: boolean
  openDrawer: () => void
  closeDrawer: () => void
}

const TarangContext = createContext<TarangContextValue | null>(null)

export interface TarangProviderProps {
  children: ReactNode
  initialFrame?: StreamFrame | null
  initialHistory?: StreamFrame[]
  initialRecovery?: RecoveryStatusItem[]
  initialMode?: ConnectionMode
  initialSynthetic?: boolean
  initialError?: string | null
  disableNetworkEffects?: boolean
}

export function TarangProvider({
  children,
  initialFrame,
  initialHistory,
  initialRecovery,
  initialMode = 'loading',
  initialSynthetic = false,
  initialError = null,
  disableNetworkEffects = false,
}: TarangProviderProps) {
  const [connectionMode, setConnectionMode] = useState<ConnectionMode>(initialMode)
  const [isSyntheticDev, setIsSyntheticDev] = useState<boolean>(initialSynthetic)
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
  const [isPaused, setIsPaused] = useState<boolean>(false)
  const [isDrawerOpen, setIsDrawerOpen] = useState<boolean>(false)
  const [connectAttempt, setConnectAttempt] = useState<number>(0)

  const currentFrameRef = useRef<StreamFrame | null>(currentFrame)
  useEffect(() => {
    currentFrameRef.current = currentFrame
  }, [currentFrame])

  const activateSyntheticFallback = useCallback(
    (scenario: CommandScenario, reason: string) => {
      const bundle = buildSyntheticScenario(scenario)
      setIsSyntheticDev(true)
      setConnectionMode('disconnected')
      setApiError(reason)
      setMachines(SYNTHETIC_DEV_MACHINES)
      setRuns(SYNTHETIC_DEV_RUNS)
      setSelectedRunId(SYNTHETIC_DEV_RUNS[0].run_id)
      setCurrentFrame(bundle.frame)
      setFrameHistory(bundle.history)
      setEvents(bundle.frame.events)
      setRecoveryStatus(bundle.recovery)
    },
    [],
  )

  const setSyntheticScenario = useCallback(
    (scenario: CommandScenario) => {
      setSyntheticScenarioState(scenario)
      if (isSyntheticDev) {
        const bundle = buildSyntheticScenario(scenario)
        setCurrentFrame(bundle.frame)
        setFrameHistory(bundle.history)
        setEvents(bundle.frame.events)
        setRecoveryStatus(bundle.recovery)
      }
    },
    [isSyntheticDev],
  )

  const pollSnapshot = useCallback(async () => {
    const [trust, sensors, eventList, recovery] = await Promise.all([
      getTrustLatest(),
      getSensorsHealth(),
      getEvents(50).catch(() => [] as SystemEvent[]),
      getRecoveryStatus().catch(() => [] as RecoveryStatusItem[]),
    ])
    const prev = currentFrameRef.current
    const safeSensors = Array.isArray(sensors) ? sensors : (prev?.modalities ?? [])
    const safeEvents = Array.isArray(eventList) ? eventList : (prev?.events ?? [])
    const safeRecovery = Array.isArray(recovery) ? recovery : []
    const synthesizedFromApi: StreamFrame = {
      seq: prev ? prev.seq + 1 : 0,
      ts: new Date().toISOString(),
      run_id: prev?.run_id || selectedRunId || 'api-poll',
      window_id: prev?.window_id || 'latest',
      source: trust.data_origin,
      data_origin: trust.data_origin,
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
    setApiError(null)
    setCurrentFrame(synthesizedFromApi)
    setFrameHistory((h) => [...h.slice(-29), synthesizedFromApi])
    if (safeEvents.length > 0) setEvents(safeEvents)
    if (safeRecovery.length > 0) setRecoveryStatus(safeRecovery)
  }, [selectedRunId])

  useEffect(() => {
    if (disableNetworkEffects) return

    let disposed = false
    let ws: WebSocket | null = null
    let pingTimer: number | null = null
    let pollTimer: number | null = null
    let reconnectTimer: number | null = null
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
    }

    const startPollingFallback = (reason?: string) => {
      if (disposed) return
      if (pollTimer !== null) return
      setConnectionMode('polling_fallback')
      if (reason) setApiError(reason)

      const runPoll = async () => {
        if (disposed) return
        try {
          await pollSnapshot()
          if (!disposed) {
            setConnectionMode('polling_fallback')
          }
        } catch (err) {
          if (!disposed) {
            const msg =
              err instanceof Error ? err.message : 'Backend telemetry polling failed'
            activateSyntheticFallback(syntheticScenario, msg)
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
          setIsSyntheticDev(false)
          setApiError(null)
          setConnectionMode('ws_connected')
          setCurrentFrame(frame)
          setFrameHistory((h) => [...h.slice(-29), frame])
          if (frame.events?.length) setEvents(frame.events)
        } catch {
          // Ignore keepalive/non-frame messages cleanly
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
          const wait = reconnectDelayMs
          reconnectDelayMs = Math.min(reconnectDelayMs * 2, 15000)
          reconnectTimer = window.setTimeout(openWebSocket, wait)
        }
      }
    }

    const bootstrap = async () => {
      setConnectionMode('loading')
      try {
        const [healthRes, machineList, runList] = await Promise.all([
          getHealth(),
          getMachines().catch(() => [] as MachineInfo[]),
          getRuns().catch(() => [] as ReplayRunSummary[]),
        ])
        if (disposed) return
        setHealth(healthRes)
        setMachines(machineList)
        setRuns(runList)
        if (runList.length > 0) {
          setSelectedRunId((cur) => cur || runList[0].run_id)
        } else {
          // Backend is healthy, verify whether snapshot exists before deciding empty vs stream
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
        const msg =
          err instanceof Error
            ? err.message
            : 'Unable to reach TARANG backend API'
        activateSyntheticFallback(syntheticScenario, msg)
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
    // Re-run only on explicit retry button click
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [connectAttempt, disableNetworkEffects])

  const retryConnection = useCallback(() => {
    setConnectAttempt((n) => n + 1)
  }, [])

  const togglePauseReplay = useCallback(async () => {
    if (isSyntheticDev) {
      setIsPaused((p) => !p)
      return
    }
    if (isPaused) {
      await resumeReplay()
      setIsPaused(false)
    } else {
      await pauseReplay()
      setIsPaused(true)
    }
  }, [isPaused, isSyntheticDev])

  const restartReplay = useCallback(async () => {
    if (isSyntheticDev) {
      setIsPaused(false)
      return
    }
    if (!selectedRunId) return
    await startReplay({ run_id: selectedRunId, speed: 1 })
    setIsPaused(false)
  }, [isSyntheticDev, selectedRunId])

  const seekToSeq = useCallback(
    async (seq: number) => {
      if (isSyntheticDev) return
      await seekReplay(seq)
    },
    [isSyntheticDev],
  )

  const triggerReconnect = useCallback(
    async (modality: Modality) => {
      if (isSyntheticDev) {
        setSyntheticScenario('recovering')
        return
      }
      await reconnect(modality)
      const updated = await getRecoveryStatus().catch(() => [] as RecoveryStatusItem[])
      if (updated.length > 0) setRecoveryStatus(updated)
    },
    [isSyntheticDev, setSyntheticScenario],
  )

  const openDrawer = useCallback(() => setIsDrawerOpen(true), [])
  const closeDrawer = useCallback(() => setIsDrawerOpen(false), [])

  return (
    <TarangContext.Provider
      value={{
        connectionMode,
        isLoading: connectionMode === 'loading',
        isSyntheticDev,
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
        syntheticScenario,
        setSyntheticScenario,
        isPaused,
        togglePauseReplay,
        restartReplay,
        seekToSeq,
        triggerReconnect,
        retryConnection,
        isDrawerOpen,
        openDrawer,
        closeDrawer,
      }}
    >
      {children}
    </TarangContext.Provider>
  )
}

// eslint-disable-next-line react-refresh/only-export-components
export function useTarang(): TarangContextValue {
  const ctx = useContext(TarangContext)
  if (!ctx) {
    throw new Error('useTarang must be used inside TarangProvider')
  }
  return ctx
}
