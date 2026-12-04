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
  deleteFailure,
  getRecoveryStatus,
  pauseReplay,
  postFailure,
  reconnect,
  resumeReplay,
  seekReplay,
  setReplayLoop,
  setReplaySpeed,
  startReplay,
  type ReplayRunSummary,
} from '../api/client'
import type {
  HealthResponse,
  MachineInfo,
  Modality,
  ModalityStatus,
  RecoveryStatusItem,
  StreamFrame,
  SystemEvent,
} from '../api/types'
import type { GuidedStepNumber } from '../components/command/GuidedDemoPanel'
import type { ReplaySpeed } from '../components/ReplayControlsBar'
import type { SourceOriginValue } from '../components/SourceBadge'
import type { CommandScenario } from '../fixtures/syntheticDev'
import { useStream, type StreamConnectionMode } from '../hooks/useStream'

export type ConnectionMode = StreamConnectionMode

export interface TarangContextValue {
  connectionMode: ConnectionMode
  isLoading: boolean
  isWakingUp: boolean
  isBrowserOnline: boolean
  wsReconnectAttempt: number
  isSyntheticDev: boolean
  isMobileReadOnly: boolean
  dataOrigin: SourceOriginValue
  apiError: string | null
  health: HealthResponse | null
  machines: MachineInfo[]
  selectedMachineId: string
  setSelectedMachineId: (id: string) => void
  timeRange: string
  setTimeRange: (range: string) => void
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
  speed: ReplaySpeed
  loopEnabled: boolean
  maxSeq: number
  measuredFps: number
  elapsedReplayS: number
  sourceGapS: number | null
  togglePauseReplay: () => Promise<void>
  restartReplay: () => Promise<void>
  changeSpeed: (speed: ReplaySpeed) => Promise<void>
  toggleLoop: () => void
  seekToSeq: (seq: number) => Promise<void>
  triggerReconnect: (modality: Modality) => Promise<void>
  refreshTelemetry: () => Promise<ModalityStatus[] | null>
  retryConnection: () => void
  isDrawerOpen: boolean
  openDrawer: () => void
  closeDrawer: () => void
  isShortcutsOpen: boolean
  openShortcuts: () => void
  closeShortcuts: () => void
  isAboutOpen: boolean
  openAbout: () => void
  closeAbout: () => void
  guidedStep: GuidedStepNumber
  guidedDismissed: boolean
  guidedBusy: boolean
  guidedAction: 'inject' | 'reconnect' | null
  setGuidedStep: (step: GuidedStepNumber) => void
  dismissGuidedDemo: () => void
  restartGuidedDemo: () => void
  injectGuidedVibrationFailure: () => Promise<void>
  reconnectAndRecoverGuided: () => Promise<void>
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
  initialRuns?: ReplayRunSummary[]
  disableNetworkEffects?: boolean
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  const tag = target.tagName
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    target.isContentEditable
  )
}

export function TarangProvider({
  children,
  initialFrame,
  initialHistory,
  initialRecovery,
  initialMode = 'loading',
  initialSynthetic = false,
  initialError = null,
  initialRuns,
  disableNetworkEffects = false,
}: TarangProviderProps) {
  const stream = useStream({
    initialFrame,
    initialHistory,
    initialRecovery,
    initialMode,
    initialSynthetic,
    initialError,
    disableNetworkEffects,
  })

  const [selectedMachineId, setSelectedMachineId] = useState<string>('')
  const [timeRange, setTimeRange] = useState<string>('15m')
  const [isPaused, setIsPaused] = useState<boolean>(false)
  const [speed, setSpeed] = useState<ReplaySpeed>(1)
  const [loopEnabled, setLoopEnabled] = useState<boolean>(true)
  const [elapsedReplayS, setElapsedReplayS] = useState<number>(0)
  const [sourceGapS, setSourceGapS] = useState<number | null>(null)
  const [isDrawerOpen, setIsDrawerOpen] = useState<boolean>(false)
  const [isShortcutsOpen, setIsShortcutsOpen] = useState<boolean>(false)
  const [isAboutOpen, setIsAboutOpen] = useState<boolean>(false)
  const [guidedStep, setGuidedStep] = useState<GuidedStepNumber>(1)
  const [guidedDismissed, setGuidedDismissed] = useState<boolean>(false)
  const [guidedAction, setGuidedAction] = useState<'inject' | 'reconnect' | null>(null)
  const [guidedFaultId, setGuidedFaultId] = useState<string | null>(null)
  const guidedBusy = guidedAction !== null
  const [isMobileReadOnly, setIsMobileReadOnly] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 640 : false,
  )

  const prevSeqRef = useRef<number>(-1)
  const prevSourceTsRef = useRef<number | null>(null)

  const runs = initialRuns && stream.runs.length === 0 ? initialRuns : stream.runs
  const effectiveSelectedRunId =
    stream.selectedRunId || stream.currentFrame?.run_id || runs[0]?.run_id || ''
  const activeRunMeta = runs.find((r) => r.run_id === effectiveSelectedRunId)
  const maxSeq = Math.max(1, (activeRunMeta?.window_count ?? 120) - 1)

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onResize = () => setIsMobileReadOnly(window.innerWidth < 640)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  // Single wall-clock playback elapsed timer (freezes cleanly on Pause, resets on Restart/run change).
  useEffect(() => {
    if (
      disableNetworkEffects ||
      isPaused ||
      stream.isLoading ||
      stream.connectionMode === 'disconnected'
    ) {
      return
    }
    let lastTick = typeof performance !== 'undefined' ? performance.now() : Date.now()
    const timer = window.setInterval(() => {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
      const deltaS = Math.max(0, (now - lastTick) / 1000)
      lastTick = now
      setElapsedReplayS((prev) => prev + deltaS)
    }, 250)
    return () => {
      window.clearInterval(timer)
    }
  }, [disableNetworkEffects, isPaused, stream.connectionMode, stream.isLoading])

  // Track irregular inter-frame source timestamp jumps & sync backend non-loop end-of-run pause.
  useEffect(() => {
    const frame = stream.currentFrame
    if (!frame) return
    const curT =
      typeof frame.source_t_start_s === 'number'
        ? frame.source_t_start_s
        : Number.isFinite(Date.parse(frame.ts))
          ? Date.parse(frame.ts) / 1000
          : null
    if (curT !== null && prevSourceTsRef.current !== null && frame.seq > prevSeqRef.current) {
      const dt = curT - prevSourceTsRef.current
      if (dt > 0.55) {
        setSourceGapS(Number((dt - 0.5).toFixed(2)))
      } else if (typeof frame.next_hop_s === 'number' && frame.next_hop_s > 0.55) {
        setSourceGapS(Number((frame.next_hop_s - 0.5).toFixed(2)))
      } else {
        setSourceGapS(null)
      }
    } else if (typeof frame.next_hop_s === 'number' && frame.next_hop_s > 0.55) {
      setSourceGapS(Number((frame.next_hop_s - 0.5).toFixed(2)))
    } else if (frame.seq === 0) {
      setSourceGapS(null)
    }
    prevSourceTsRef.current = curT

    if (
      !loopEnabled &&
      ((frame.replay_paused === true && !isPaused) ||
        (prevSeqRef.current >= maxSeq - 1 && frame.seq === 0 && !isPaused))
    ) {
      prevSeqRef.current = frame.seq
      stream.setPausedGuard(true)
      if (!stream.isSyntheticDev && !disableNetworkEffects && frame.replay_paused !== true) {
        void pauseReplay().catch(() => {})
      }
      setIsPaused(true)
      return
    }
    prevSeqRef.current = frame.seq
  }, [
    disableNetworkEffects,
    isPaused,
    loopEnabled,
    maxSeq,
    stream,
    stream.currentFrame,
    stream.isSyntheticDev,
  ])

  const selectRun = useCallback(
    async (runId: string) => {
      stream.setSelectedRunId(runId)
      stream.resetFpsWindow()
      setElapsedReplayS(0)
      setSourceGapS(null)
      prevSourceTsRef.current = null
      if (stream.isSyntheticDev || disableNetworkEffects || !runId) return
      try {
        stream.setPausedGuard(false)
        await startReplay({ run_id: runId, speed, loop: loopEnabled })
        setIsPaused(false)
        await stream.refreshTelemetry()
      } catch {
        // Keep selected run id; transport banner shows any backend error
      }
    },
    [disableNetworkEffects, loopEnabled, speed, stream],
  )

  const togglePauseReplay = useCallback(async () => {
    if (stream.isSyntheticDev || disableNetworkEffects) {
      const nextPaused = !isPaused
      stream.setPausedGuard(nextPaused)
      setIsPaused(nextPaused)
      return
    }
    if (isPaused) {
      stream.setPausedGuard(false)
      await resumeReplay()
      setIsPaused(false)
      await stream.refreshTelemetry()
    } else {
      stream.setPausedGuard(true)
      setIsPaused(true)
      await pauseReplay()
    }
  }, [disableNetworkEffects, isPaused, stream])

  const restartReplay = useCallback(async () => {
    setElapsedReplayS(0)
    setSourceGapS(null)
    prevSourceTsRef.current = null
    stream.resetFpsWindow()
    stream.setPausedGuard(false)
    if (stream.isSyntheticDev || disableNetworkEffects) {
      setIsPaused(false)
      return
    }
    const rid = effectiveSelectedRunId
    if (!rid) return
    await startReplay({ run_id: rid, speed, loop: loopEnabled })
    setIsPaused(false)
    await stream.refreshTelemetry()
  }, [disableNetworkEffects, effectiveSelectedRunId, loopEnabled, speed, stream])

  const changeSpeed = useCallback(
    async (nextSpeed: ReplaySpeed) => {
      setSpeed(nextSpeed)
      stream.resetFpsWindow()
      if (stream.isSyntheticDev || disableNetworkEffects) return
      await setReplaySpeed(nextSpeed).catch(() => {})
    },
    [disableNetworkEffects, stream],
  )

  const toggleLoop = useCallback(() => {
    setLoopEnabled((cur) => {
      const next = !cur
      if (!stream.isSyntheticDev && !disableNetworkEffects) {
        void setReplayLoop(next).catch(() => {})
      }
      return next
    })
  }, [disableNetworkEffects, stream.isSyntheticDev])

  const seekToSeq = useCallback(
    async (seq: number) => {
      const bounded = Math.max(0, Math.min(maxSeq, Math.round(seq)))
      stream.resetFpsWindow()
      if (stream.isSyntheticDev || disableNetworkEffects) return
      await seekReplay(bounded)
      await stream.refreshTelemetry()
    },
    [disableNetworkEffects, maxSeq, stream],
  )

  const triggerReconnect = useCallback(
    async (modality: Modality) => {
      if (stream.isSyntheticDev) {
        stream.setSyntheticScenario('recovering')
        return
      }
      await reconnect(modality)
      const updated = await getRecoveryStatus().catch(() => [] as RecoveryStatusItem[])
      if (updated.length > 0) stream.setRecoveryStatus(updated)
    },
    [stream],
  )

  const injectGuidedVibrationFailure = useCallback(async () => {
    setGuidedAction('inject')
    try {
      if (stream.isSyntheticDev) {
        stream.setSyntheticScenario('failed')
        setGuidedStep(3)
        return
      }
      const created = await postFailure({
        modality: 'vibration',
        type: 'dropout',
        severity: 1.0,
        start_s: 0,
        duration_s: 600,
        seed: 42,
      })
      setGuidedFaultId(created.fault_id)
      await stream.refreshTelemetry()
      setGuidedStep(3)
    } finally {
      setGuidedAction(null)
    }
  }, [stream])

  const reconnectAndRecoverGuided = useCallback(async () => {
    setGuidedAction('reconnect')
    try {
      if (stream.isSyntheticDev) {
        stream.setSyntheticScenario('recovering')
        setGuidedStep(4)
        return
      }
      if (guidedFaultId) {
        await deleteFailure(guidedFaultId).catch(() => {})
        setGuidedFaultId(null)
      }
      await reconnect('vibration').catch(() => {})
      await stream.refreshTelemetry()
      setGuidedStep(1)
    } finally {
      setGuidedAction(null)
    }
  }, [guidedFaultId, stream])

  const openDrawer = useCallback(() => setIsDrawerOpen(true), [])
  const closeDrawer = useCallback(() => setIsDrawerOpen(false), [])
  const openShortcuts = useCallback(() => setIsShortcutsOpen(true), [])
  const closeShortcuts = useCallback(() => setIsShortcutsOpen(false), [])
  const openAbout = useCallback(() => setIsAboutOpen(true), [])
  const closeAbout = useCallback(() => setIsAboutOpen(false), [])
  const dismissGuidedDemo = useCallback(() => setGuidedDismissed(true), [])
  const restartGuidedDemo = useCallback(() => {
    setGuidedDismissed(false)
    setGuidedStep(1)
  }, [])

  // Global keyboard shortcuts with ? help dialog & Escape dismissal
  useEffect(() => {
    if (typeof window === 'undefined') return
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        if (isShortcutsOpen) setIsShortcutsOpen(false)
        if (isAboutOpen) setIsAboutOpen(false)
        if (isDrawerOpen) setIsDrawerOpen(false)
        return
      }

      if (isEditableElement(event.target) || event.metaKey || event.ctrlKey || event.altKey) {
        return
      }

      if (event.key === '?') {
        event.preventDefault()
        setIsShortcutsOpen((o) => !o)
        return
      }

      if (isMobileReadOnly) return

      if (event.key === ' ') {
        event.preventDefault()
        void togglePauseReplay()
      } else if (event.key === 'ArrowRight') {
        event.preventDefault()
        const curSeq = stream.currentFrame?.seq ?? 0
        void seekToSeq(curSeq + 1)
      } else if (event.key === 'ArrowLeft') {
        event.preventDefault()
        const curSeq = stream.currentFrame?.seq ?? 0
        void seekToSeq(curSeq - 1)
      } else if (event.key === '1' || event.key === '2' || event.key === '4') {
        void changeSpeed(Number(event.key) as ReplaySpeed)
      } else if (event.key === 't' || event.key === 'T') {
        setIsDrawerOpen((o) => !o)
      } else if (event.key === 'g' || event.key === 'G') {
        setGuidedDismissed((d) => !d)
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [
    changeSpeed,
    isAboutOpen,
    isDrawerOpen,
    isMobileReadOnly,
    isShortcutsOpen,
    seekToSeq,
    stream.currentFrame?.seq,
    togglePauseReplay,
  ])

  return (
    <TarangContext.Provider
      value={{
        connectionMode: stream.connectionMode,
        isLoading: stream.isLoading,
        isWakingUp: stream.isWakingUp,
        isBrowserOnline: stream.isBrowserOnline,
        wsReconnectAttempt: stream.wsReconnectAttempt,
        isSyntheticDev: stream.isSyntheticDev,
        isMobileReadOnly,
        dataOrigin: stream.dataOrigin,
        apiError: stream.apiError,
        health: stream.health,
        machines: stream.machines,
        selectedMachineId:
          selectedMachineId ||
          stream.currentFrame?.machine?.id ||
          stream.machines[0]?.id ||
          'CNC MILL / VM20i',
        setSelectedMachineId,
        timeRange,
        setTimeRange,
        runs,
        selectedRunId: effectiveSelectedRunId,
        setSelectedRunId: (rid) => {
          void selectRun(rid)
        },
        currentFrame: stream.currentFrame,
        frameHistory: stream.frameHistory,
        events: stream.events,
        recoveryStatus: stream.recoveryStatus,
        syntheticScenario: stream.syntheticScenario,
        setSyntheticScenario: stream.setSyntheticScenario,
        isPaused,
        speed,
        loopEnabled,
        maxSeq,
        measuredFps: isPaused ? 0 : stream.measuredFps,
        elapsedReplayS,
        sourceGapS,
        togglePauseReplay,
        restartReplay,
        changeSpeed,
        toggleLoop,
        seekToSeq,
        triggerReconnect,
        refreshTelemetry: stream.refreshTelemetry,
        retryConnection: stream.retryConnection,
        isDrawerOpen,
        openDrawer,
        closeDrawer,
        isShortcutsOpen,
        openShortcuts,
        closeShortcuts,
        isAboutOpen,
        openAbout,
        closeAbout,
        guidedStep,
        guidedDismissed,
        guidedBusy,
        guidedAction,
        setGuidedStep,
        dismissGuidedDemo,
        restartGuidedDemo,
        injectGuidedVibrationFailure,
        reconnectAndRecoverGuided,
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
