import type { ReplayRunSummary } from '../api/client'
import { formatGroundTruthLabel } from '../utils/modalityMeta'

const REPLAY_SPEEDS = [1, 2, 4] as const
export type ReplaySpeed = (typeof REPLAY_SPEEDS)[number]

export interface ReplayControlsBarProps {
  runs: ReplayRunSummary[]
  selectedRunId: string
  onSelectRun: (runId: string) => void
  isPaused: boolean
  onTogglePause: () => Promise<void> | void
  onRestart: () => Promise<void> | void
  speed: ReplaySpeed
  onChangeSpeed: (speed: ReplaySpeed) => Promise<void> | void
  currentSeq: number
  maxSeq: number
  onSeek: (seq: number) => Promise<void> | void
  loopEnabled: boolean
  onToggleLoop: () => void
  onOpenShortcuts: () => void
  sourceTs?: string | null
  sourceTStartS?: number | null
  elapsedReplayS?: number
  measuredFps?: number
  sourceGapS?: number | null
  disabled?: boolean
}

function formatDurationMmSs(seconds: number): string {
  const whole = Math.max(0, Math.floor(seconds))
  const mins = Math.floor(whole / 60)
  const secs = whole % 60
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`
}

function formatSourceTimestamp(
  sourceTs?: string | null,
  sourceTStartS?: number | null,
): string {
  const offset =
    typeof sourceTStartS === 'number' && Number.isFinite(sourceTStartS)
      ? `t=${sourceTStartS.toFixed(1)}s`
      : null
  let utcClock: string | null = null
  if (sourceTs) {
    const parsed = new Date(sourceTs)
    if (!Number.isNaN(parsed.getTime())) {
      utcClock = parsed.toISOString().slice(11, 19) + 'Z'
    }
  }
  if (offset && utcClock) return `${offset} · ${utcClock}`
  if (offset) return offset
  if (utcClock) return utcClock
  return '—'
}

export function ReplayControlsBar({
  runs,
  selectedRunId,
  onSelectRun,
  isPaused,
  onTogglePause,
  onRestart,
  speed,
  onChangeSpeed,
  currentSeq,
  maxSeq,
  onSeek,
  loopEnabled,
  onToggleLoop,
  onOpenShortcuts,
  sourceTs,
  sourceTStartS,
  elapsedReplayS = 0,
  measuredFps = 0,
  sourceGapS = null,
  disabled = false,
}: ReplayControlsBarProps) {
  const safeMax = Math.max(1, maxSeq)
  const clampedSeq = Math.min(safeMax, Math.max(0, currentSeq))
  const endedAtTail = !loopEnabled && isPaused && clampedSeq >= safeMax
  const displayFps = isPaused ? 0 : Math.max(0, measuredFps)

  return (
    <div
      aria-label="Replay playback controls"
      className="bg-white border-b border-[#E6E9EC] px-4 md:px-6 py-2 flex flex-wrap items-center justify-between gap-3 text-xs"
    >
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <label className="inline-flex items-center gap-1.5 text-[#475569] font-mono">
          <span className="text-[11px] uppercase">Run</span>
          <select
            aria-label="Replay run picker"
            value={selectedRunId}
            disabled={disabled || runs.length === 0}
            onChange={(e) => onSelectRun(e.target.value)}
            className="h-8 w-[220px] max-w-[230px] rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] px-2 text-xs font-mono text-[#0F1B22] disabled:opacity-60"
          >
            {runs.length === 0 ? (
              <option value={selectedRunId || ''}>{selectedRunId || 'Loading runs...'}</option>
            ) : (
              runs.map((run) => {
                const truth = formatGroundTruthLabel(run)
                const optionLabel = truth
                  ? `${run.run_id} (${truth})`
                  : (run.label ?? run.run_id)
                return (
                  <option key={run.run_id} value={run.run_id}>
                    {optionLabel}
                  </option>
                )
              })
            )}
          </select>
        </label>

        <button
          type="button"
          disabled={disabled}
          onClick={() => void onTogglePause()}
          className="h-8 px-3 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] font-semibold text-[#0F1B22] disabled:opacity-60"
        >
          {isPaused ? 'Play' : 'Pause'}
        </button>

        <button
          type="button"
          disabled={disabled}
          onClick={() => void onRestart()}
          className="h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-white hover:bg-[#F8FAFC] font-medium text-[#0F1B22] disabled:opacity-60"
        >
          Restart
        </button>

        <div
          role="group"
          aria-label="Replay speed"
          className="inline-flex rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] p-0.5"
        >
          {REPLAY_SPEEDS.map((s) => (
            <button
              key={s}
              type="button"
              disabled={disabled}
              aria-pressed={speed === s}
              onClick={() => void onChangeSpeed(s)}
              className={`px-2 py-1 rounded-md font-mono text-[11px] font-semibold transition-colors disabled:opacity-60 ${
                speed === s
                  ? 'bg-[#0E7C7B] text-white'
                  : 'text-[#475569] hover:text-[#0F1B22]'
              }`}
            >
              {s}x
            </button>
          ))}
        </div>

        <button
          type="button"
          data-testid="replay-loop-indicator"
          aria-pressed={loopEnabled}
          disabled={disabled}
          onClick={onToggleLoop}
          className={`h-8 px-2.5 rounded-lg border font-mono text-[11px] font-semibold transition-colors disabled:opacity-60 ${
            loopEnabled
              ? 'bg-[#D7F2EA] text-[#0A5C5B] border-[#0E7C7B]/35'
              : 'bg-white text-[#475569] border-[#E6E9EC] hover:bg-[#F8FAFC]'
          }`}
        >
          Loop: {loopEnabled ? 'On' : 'Off'}
        </button>

        <span
          data-testid="replay-fps-readout"
          title="Observed frame arrival rate (Hz / FPS), separate from speed multiplier"
          className="h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] inline-flex items-center font-mono text-[11px] font-semibold text-[#0F1B22] tabular-nums"
        >
          {displayFps.toFixed(1)} FPS
        </span>

        {endedAtTail && (
          <span
            data-testid="replay-ended-badge"
            className="h-7 px-2 rounded-md bg-[#FFF7ED] border border-[#F5921E]/40 text-[#9A3412] font-mono text-[11px] font-semibold inline-flex items-center"
          >
            End of Run
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-3 min-w-[240px] flex-1 justify-end">
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[#475569] tabular-nums">
          <span
            data-testid="replay-source-timestamp"
            title="Recorded dataset timestamp from active frame"
            className="px-2 py-1 rounded bg-[#F8FAFC] border border-[#E6E9EC]"
          >
            Source: {formatSourceTimestamp(sourceTs, sourceTStartS)}
          </span>
          {sourceGapS !== null && sourceGapS > 0 && (
            <span
              data-testid="replay-gap-badge"
              title="Non-uniform time gap between consecutive recorded machining windows"
              className="px-2 py-1 rounded bg-[#FFF7ED] border border-[#F5921E]/40 text-[#9A3412] font-semibold"
            >
              Gap +{sourceGapS.toFixed(1)}s
            </span>
          )}
          <span
            data-testid="replay-elapsed-time"
            title="Wall-clock elapsed playback duration"
            className="px-2 py-1 rounded bg-[#F8FAFC] border border-[#E6E9EC]"
          >
            Elapsed: {formatDurationMmSs(elapsedReplayS)}
          </span>
        </div>

        <label className="flex items-center gap-2 min-w-[190px] max-w-xs flex-1">
          <span
            data-testid="replay-frame-counter"
            className="text-[11px] font-mono text-[#475569] shrink-0 tabular-nums"
          >
            Frame {clampedSeq}/{safeMax}
          </span>
          <input
            type="range"
            aria-label="Replay frame scrubber"
            min={0}
            max={safeMax}
            value={clampedSeq}
            disabled={disabled}
            onChange={(e) => void onSeek(Number(e.target.value))}
            className="w-full accent-[#0E7C7B] disabled:opacity-60"
          />
        </label>

        <button
          type="button"
          aria-label="Keyboard shortcuts help"
          onClick={onOpenShortcuts}
          className="h-8 px-2.5 rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] hover:bg-[#F1F5F9] font-mono font-bold text-[#0F1B22]"
        >
          ? Shortcuts
        </button>
      </div>
    </div>
  )
}
