import {
  createContext,
  useCallback,
  useContext,
  useState,
  type ReactNode,
} from 'react'
import {
  getRecoveryStatus,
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
  ModalityStatus,
  RecoveryStatusItem,
  StreamFrame,
  SystemEvent,
} from '../api/types'
import type { SourceOriginValue } from '../components/SourceBadge'
import type { CommandScenario } from '../fixtures/syntheticDev'
import { useStream, type StreamConnectionMode } from '../hooks/useStream'

export type ConnectionMode = StreamConnectionMode

export interface TarangContextValue {
  connectionMode: ConnectionMode
  isLoading: boolean
  isSyntheticDev: boolean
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
  togglePauseReplay: () => Promise<void>
  restartReplay: () => Promise<void>
  seekToSeq: (seq: number) => Promise<void>
  triggerReconnect: (modality: Modality) => Promise<void>
  refreshTelemetry: () => Promise<ModalityStatus[] | null>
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
  const [isDrawerOpen, setIsDrawerOpen] = useState<boolean>(false)

  const togglePauseReplay = useCallback(async () => {
    if (stream.isSyntheticDev) {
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
  }, [isPaused, stream.isSyntheticDev])

  const restartReplay = useCallback(async () => {
    if (stream.isSyntheticDev) {
      setIsPaused(false)
      return
    }
    if (!stream.selectedRunId) return
    await startReplay({ run_id: stream.selectedRunId, speed: 1 })
    setIsPaused(false)
  }, [stream.isSyntheticDev, stream.selectedRunId])

  const seekToSeq = useCallback(
    async (seq: number) => {
      if (stream.isSyntheticDev) return
      await seekReplay(seq)
    },
    [stream.isSyntheticDev],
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

  const openDrawer = useCallback(() => setIsDrawerOpen(true), [])
  const closeDrawer = useCallback(() => setIsDrawerOpen(false), [])

  return (
    <TarangContext.Provider
      value={{
        connectionMode: stream.connectionMode,
        isLoading: stream.isLoading,
        isSyntheticDev: stream.isSyntheticDev,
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
        runs: stream.runs,
        selectedRunId: stream.selectedRunId,
        setSelectedRunId: stream.setSelectedRunId,
        currentFrame: stream.currentFrame,
        frameHistory: stream.frameHistory,
        events: stream.events,
        recoveryStatus: stream.recoveryStatus,
        syntheticScenario: stream.syntheticScenario,
        setSyntheticScenario: stream.setSyntheticScenario,
        isPaused,
        togglePauseReplay,
        restartReplay,
        seekToSeq,
        triggerReconnect,
        refreshTelemetry: stream.refreshTelemetry,
        retryConnection: stream.retryConnection,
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
