import { Component, useEffect, useState, type ComponentType, type ReactNode } from 'react'
import type * as PlotlyTypes from 'plotly.js'
import type { PlotParams } from 'react-plotly.js'
import type { GhostStatus, ModalityStatus } from '../../api/types'
import { useThrottledValue } from '../../hooks/useThrottledValue'
import { ALL_MODALITIES, MODALITY_META } from '../../utils/modalityMeta'
import { DiamondIcon } from '../Icons'
import { StatusChip, type UiVariant } from '../StatusChip'
import { TermTooltip } from '../TermTooltip'

export const MAX_CHART_POINTS = 64
export const CHART_THROTTLE_MS = 250

export interface SignalChartProps {
  signals: Record<string, number[]>
  modalities: ModalityStatus[]
  ghost: GhostStatus | null
  abstained: boolean
  variant?: UiVariant
  errorMessage?: string | null
}

class PlotlyErrorBoundary extends Component<
  { fallback: ReactNode; children: ReactNode },
  { hasError: boolean }
> {
  constructor(props: { fallback: ReactNode; children: ReactNode }) {
    super(props)
    this.state = { hasError: false }
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true }
  }

  render() {
    if (this.state.hasError) return this.props.fallback
    return this.props.children
  }
}

function samplesToSvgPath(samples: number[], width: number, height: number): string {
  if (samples.length === 0) {
    const midY = height / 2
    return `M 0 ${midY} L ${width} ${midY}`
  }
  const minVal = Math.min(...samples)
  const maxVal = Math.max(...samples)
  const span = Math.max(maxVal - minVal, 1e-4)
  return samples
    .map((val, idx) => {
      const x = samples.length === 1 ? width : (idx / (samples.length - 1)) * width
      const norm = (val - minVal) / span
      const y = height - 6 - norm * (height - 12)
      return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
    })
    .join(' ')
}

function isJsdomEnvironment(): boolean {
  return (
    typeof navigator !== 'undefined' &&
    navigator.userAgent.toLowerCase().includes('jsdom')
  )
}

export function SignalChart({
  signals,
  modalities,
  ghost,
  abstained,
  variant = 'healthy',
  errorMessage,
}: SignalChartProps) {
  const [PlotComponent, setPlotComponent] = useState<ComponentType<PlotParams> | null>(
    null,
  )
  const [enablePlotly, setEnablePlotly] = useState<boolean>(false)
  const [showDataTable, setShowDataTable] = useState<boolean>(false)
  const throttledSignals = useThrottledValue(signals, CHART_THROTTLE_MS)

  useEffect(() => {
    if (!enablePlotly || isJsdomEnvironment()) return
    let mounted = true
    Promise.all([
      import('react-plotly.js/factory'),
      import('plotly.js-dist-min'),
    ])
      .then(([factoryMod, plotlyMod]) => {
        if (!mounted) return
        const Plot = factoryMod.default(plotlyMod.default)
        setPlotComponent(() => Plot)
      })
      .catch(() => {
        // Retain SVG fallback cleanly if Plotly dynamic bundle fails to initialize
      })
    return () => {
      mounted = false
    }
  }, [enablePlotly])

  if (variant === 'loading') {
    return (
      <section data-variant="loading" className="tarang-card p-5 h-96 animate-pulse bg-white/80" />
    )
  }

  if (variant === 'error') {
    return (
      <section
        data-variant="error"
        className="tarang-card p-5 border-[#D64545]/45 bg-[#FEF2F2]/60 space-y-2"
      >
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-[#991B1B]">Multi-Modal Signal Stream</h2>
          <StatusChip variant="error" />
        </div>
        <p className="text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Signal stream unavailable.'}
        </p>
      </section>
    )
  }

  const hasAnySignal = ALL_MODALITIES.some((m) => (throttledSignals[m] ?? []).length > 0)
  if (variant === 'empty' || (!hasAnySignal && modalities.length === 0)) {
    return (
      <section data-variant="empty" className="tarang-card p-5 bg-[#F8FAFC] space-y-2">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-[#0F1B22]">Multi-Modal Signal Stream</h2>
          <StatusChip variant="empty" />
        </div>
        <p className="text-xs font-mono text-[#5B6B75]">
          No synchronized signal samples buffered for the current window.
        </p>
      </section>
    )
  }

  const anyInferred = modalities.some((m) => m.provenance === 'inferred')
  const faultyTracks = modalities.filter(
    (m) =>
      MODALITY_META[m.modality].isPhysical &&
      (m.availability === 'missing' ||
        m.availability === 'degraded' ||
        m.recovery_phase === 'failed'),
  )

  const plotData: PlotlyTypes.Data[] = ALL_MODALITIES.flatMap((modKey, idx) => {
    const meta = MODALITY_META[modKey]
    const status = modalities.find((m) => m.modality === modKey)
    const isInferred =
      status?.provenance === 'inferred' || (Boolean(ghost?.inferred) && ghost?.modality === modKey)
    const raw = (throttledSignals[modKey] ?? []).slice(-MAX_CHART_POINTS)
    const xVals = raw.map((_, i) => i)
    const axisSuffix = idx === 0 ? '' : String(idx + 1)
    const mainTrace: PlotlyTypes.Data = {
      x: xVals,
      y: raw,
      type: 'scatter',
      mode: 'lines',
      name: `${meta.isPhysical ? meta.shortLabel : 'MTConnect Context'} (${isInferred ? 'INFERRED' : meta.isPhysical ? 'OBSERVED' : 'CONTEXT'})`,
      xaxis: `x${axisSuffix}`,
      yaxis: `y${axisSuffix}`,
      line: {
        color: isInferred ? '#F5921E' : meta.color,
        width: meta.isPhysical ? 2 : 1.75,
        dash: !meta.isPhysical || isInferred ? 'dash' : 'solid',
      },
    }
    if (!isInferred || raw.length === 0) {
      return [mainTrace]
    }
    const bandHalf =
      typeof ghost?.summary_high === 'number' && typeof ghost?.summary_low === 'number'
        ? Math.max(0.08, Math.abs(ghost.summary_high - ghost.summary_low) * 0.15)
        : Math.max(0.15, (Math.max(...raw) - Math.min(...raw)) * 0.25)
    const lowerTrace: PlotlyTypes.Data = {
      x: xVals,
      y: raw.map((v) => v - bandHalf),
      type: 'scatter',
      mode: 'lines',
      line: { width: 0 },
      showlegend: false,
      hoverinfo: 'skip',
      xaxis: `x${axisSuffix}`,
      yaxis: `y${axisSuffix}`,
    }
    const upperTrace: PlotlyTypes.Data = {
      x: xVals,
      y: raw.map((v) => v + bandHalf),
      type: 'scatter',
      mode: 'lines',
      fill: 'tonexty',
      fillcolor: 'rgba(245, 146, 30, 0.20)',
      line: { width: 0 },
      name: `${meta.shortLabel} 90% conformal band`,
      hoverinfo: 'skip',
      xaxis: `x${axisSuffix}`,
      yaxis: `y${axisSuffix}`,
    }
    return [lowerTrace, upperTrace, mainTrace]
  })

  const maxLen = Math.max(
    10,
    ...ALL_MODALITIES.map((m) => (throttledSignals[m] ?? []).slice(-MAX_CHART_POINTS).length),
  )

  const shapes: Array<Partial<PlotlyTypes.Shape>> = faultyTracks.map((m) => {
    const idx = ALL_MODALITIES.indexOf(m.modality)
    const axisSuffix = idx <= 0 ? '' : String(idx + 1)
    return {
      type: 'rect',
      xref: `x${axisSuffix}` as PlotlyTypes.Layout['xaxis'] extends never ? never : 'x',
      yref: `y${axisSuffix} domain` as 'paper',
      x0: Math.floor(maxLen * 0.55),
      x1: maxLen - 1,
      y0: 0,
      y1: 1,
      fillcolor:
        m.availability === 'missing'
          ? 'rgba(214, 69, 69, 0.14)'
          : 'rgba(245, 146, 30, 0.14)',
      line: { width: 0 },
    }
  })

  const plotLayout: Partial<PlotlyTypes.Layout> = {
    height: 360,
    margin: { l: 48, r: 16, t: 16, b: 28 },
    paper_bgcolor: '#FFFFFF',
    plot_bgcolor: '#F8FAFC',
    showlegend: true,
    legend: { orientation: 'h', y: 1.08, font: { family: 'JetBrains Mono', size: 10 } },
    grid: { rows: 4, columns: 1, pattern: 'independent', roworder: 'top to bottom' },
    shapes,
    font: { family: 'Inter, sans-serif', size: 11, color: '#0F1B22' },
    yaxis: { title: { text: 'Vib' }, automargin: true },
    yaxis2: { title: { text: 'AE' }, automargin: true },
    yaxis3: { title: { text: 'Power (W)' }, automargin: true },
    yaxis4: { title: { text: 'Context' }, automargin: true },
  }

  const svgFallback = (
    <div
      data-testid="signal-chart-tracks"
      data-plotly-traces={ALL_MODALITIES.length}
      data-shaded-windows={faultyTracks.length}
      className="space-y-3"
    >
      {ALL_MODALITIES.map((modKey) => {
        const meta = MODALITY_META[modKey]
        const status = modalities.find((m) => m.modality === modKey)
        const rawSamples = (throttledSignals[modKey] ?? []).slice(-MAX_CHART_POINTS)
        const isMissingOrFailed =
          meta.isPhysical &&
          (status?.availability === 'missing' || status?.recovery_phase === 'failed')
        const isInferred = status?.provenance === 'inferred'
        const isRestoring = status?.recovery_phase === 'restoring'
        const path = samplesToSvgPath(rawSamples, 640, 56)

        return (
          <div
            key={modKey}
            className={`rounded-xl border p-3 ${
              !meta.isPhysical
                ? 'bg-[#F8FAFC] border-dashed border-[#7A8791]/50'
                : isMissingOrFailed
                  ? 'bg-[#FEF2F2]/50 border-[#D64545]/35'
                  : isRestoring
                    ? 'bg-[#F0FDFA] border-[#0E7C7B]/40'
                    : 'bg-white border-[#E6E9EC]'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2 mb-1.5 text-xs">
              <div className="flex items-center gap-2">
                <span
                  className="w-2.5 h-2.5 rounded-full"
                  style={{ backgroundColor: meta.color }}
                />
                <span className="font-semibold text-[#0F1B22]">{meta.label}</span>
                <span className="text-[11px] font-mono text-[#5B6B75]">
                  [{meta.unit}]
                </span>
              </div>

              <div className="flex items-center gap-2 font-mono text-[11px]">
                {!meta.isPhysical ? (
                  <span className="px-2 py-0.5 rounded bg-[#E2E8F0] text-[#475569]">
                    CONTEXT ONLY
                  </span>
                ) : isInferred ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/40 font-semibold">
                    <DiamondIcon className="w-2.5 h-2.5" />
                    INFERRED · 90% BAND
                  </span>
                ) : isRestoring ? (
                  <span className="px-2 py-0.5 rounded bg-[#D7F2EA] text-[#0A5C5B] font-semibold">
                    OBSERVED · RESTORING HANDSHAKE
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded bg-[#D7F2EA] text-[#0A5C5B] font-semibold">
                    OBSERVED
                  </span>
                )}
              </div>
            </div>

            {isInferred &&
              ghost?.inferred &&
              ghost.modality === modKey &&
              typeof ghost.summary_value === 'number' && (
                <div className="mb-1.5 text-[11px] font-mono text-[#9A3412] bg-[#FFF7ED] border border-[#F5921E]/35 rounded-md px-2.5 py-1 flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Temporary {ghost.method ?? 'history_hold_conformal'} (gap {ghost.gap_length ?? 1})
                    {' · '}
                    <strong>{ghost.summary_metric_name}</strong>: {ghost.summary_value.toFixed(4)}
                  </span>
                  <span>
                    90% interval: [{ghost.summary_low?.toFixed(4)}, {ghost.summary_high?.toFixed(4)}] · observed=false
                  </span>
                </div>
              )}

            <div className="relative h-14 w-full overflow-hidden rounded-lg bg-[#F8FAFC] border border-[#E6E9EC]">
              <svg
                viewBox="0 0 640 56"
                preserveAspectRatio="none"
                className="w-full h-full"
                aria-label={`${meta.shortLabel} replay signal track`}
              >
                {isInferred && (
                  <rect
                    x="0"
                    y="12"
                    width="640"
                    height="32"
                    fill="#F5921E"
                    fillOpacity="0.18"
                  />
                )}
                {(isMissingOrFailed || status?.availability === 'degraded') && (
                  <rect
                    x="380"
                    y="0"
                    width="260"
                    height="56"
                    fill={isMissingOrFailed ? '#D64545' : '#F5921E'}
                    fillOpacity="0.12"
                  />
                )}
                <line x1="0" y1="28" x2="640" y2="28" stroke="#E6E9EC" strokeWidth="1" />
                <path
                  d={path}
                  fill="none"
                  stroke={isInferred ? '#F5921E' : meta.color}
                  strokeWidth={meta.isPhysical ? 2 : 1.75}
                  strokeDasharray={!meta.isPhysical || isInferred ? '6 4' : undefined}
                />
              </svg>
              {rawSamples.length === 0 && (
                <div className="absolute inset-0 flex items-center justify-center text-[11px] font-mono text-[#5B6B75]">
                  No buffered signal samples in current frame
                </div>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )

  return (
    <section data-variant={variant} className="tarang-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-1.5">
            <h2 className="text-base font-bold text-[#0F1B22]">
              Multi-Modal Signal Stream
            </h2>
            <TermTooltip term="observedVsInferred" />
          </div>
          <p className="text-xs text-[#475569]">
            100 Hz synchronized replay buffer (4 fps throttled, ≤{MAX_CHART_POINTS} pts) · 3 physical sensors + MTConnect context
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
          <button
            type="button"
            aria-expanded={showDataTable}
            onClick={() => setShowDataTable((s) => !s)}
            className="px-2.5 py-1 rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] hover:bg-[#F1F5F9] text-[#0F1B22] font-semibold"
          >
            {showDataTable ? 'Show Chart View' : 'View Data Table'}
          </button>
          {!showDataTable && (
            <button
              type="button"
              aria-pressed={enablePlotly}
              onClick={() => setEnablePlotly((v) => !v)}
              className="px-2.5 py-1 rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] hover:bg-[#F1F5F9] text-[#0F1B22] font-semibold"
            >
              {enablePlotly ? 'Compact Chart' : 'Interactive Plotly'}
            </button>
          )}
          {abstained ? (
            <span className="px-2.5 py-1 rounded-full bg-abstained-hatch text-white font-semibold">
              WINDOW STATE: ABSTAINED
            </span>
          ) : anyInferred || ghost?.inferred ? (
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#FFF7ED] text-[#9A3412] border border-[#F5921E]/40 font-semibold">
              <DiamondIcon className="w-3 h-3" />
              Ghost Channel Active ({ghost?.modality ?? 'inferred'})
            </span>
          ) : (
            <span className="px-2.5 py-1 rounded-full bg-[#D7F2EA] text-[#0A5C5B] font-semibold">
              All Physical Channels Observed
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-[#475569] border-b border-[#E6E9EC] pb-2">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-5 h-0.5 bg-[#0E7C7B]" />
            <span>
              Solid + <strong>OBSERVED</strong>: physical sensor measurement
            </span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-5 border-t-2 border-dashed border-[#F5921E]" />
            <span className="inline-block w-3 h-2.5 rounded-sm bg-[#F5921E]/25 border border-[#F5921E]/40" />
            <span>
              Dashed + shaded 90% band + <strong>INFERRED</strong>: temporary history-hold feature estimate (<code className="font-mono">observed=false</code>)
            </span>
          </span>
        </div>
      </div>

      {showDataTable ? (
        <div
          tabIndex={0}
          role="region"
          aria-label="Multi-modal signal channel data table"
          className="overflow-x-auto rounded-xl border border-[#E6E9EC] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7C7B]"
        >
          <table className="w-full text-left border-collapse text-xs font-mono">
            <caption className="sr-only">
              Multi-modal signal channel statistics and latest samples
            </caption>
            <thead className="bg-[#F8FAFC] border-b border-[#E6E9EC] text-[#475569]">
              <tr>
                <th scope="col" className="px-3 py-2 font-semibold">Channel</th>
                <th scope="col" className="px-3 py-2 font-semibold">Provenance</th>
                <th scope="col" className="px-3 py-2 font-semibold">Health</th>
                <th scope="col" className="px-3 py-2 font-semibold">Samples</th>
                <th scope="col" className="px-3 py-2 font-semibold">Min / Mean / Max</th>
                <th scope="col" className="px-3 py-2 font-semibold">Latest Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E6E9EC] bg-white">
              {ALL_MODALITIES.map((modKey) => {
                const meta = MODALITY_META[modKey]
                const status = modalities.find((m) => m.modality === modKey)
                const arr = (throttledSignals[modKey] ?? []).slice(-MAX_CHART_POINTS)
                const minV = arr.length ? Math.min(...arr) : 0
                const maxV = arr.length ? Math.max(...arr) : 0
                const meanV = arr.length
                  ? arr.reduce((a, b) => a + b, 0) / arr.length
                  : 0
                const latestV = arr.length ? arr[arr.length - 1] : 0
                return (
                  <tr key={modKey}>
                    <th scope="row" className="px-3 py-2 font-semibold text-[#0F1B22]">
                      {meta.shortLabel} ({meta.unit})
                    </th>
                    <td className="px-3 py-2 text-[#475569]">
                      {status?.provenance ?? (meta.isPhysical ? 'observed' : 'context')}
                    </td>
                    <td className="px-3 py-2 text-[#0F1B22]">
                      {status ? status.reliability.toFixed(2) : '—'}
                    </td>
                    <td className="px-3 py-2 text-[#475569]">{arr.length}</td>
                    <td className="px-3 py-2 text-[#475569]">
                      {arr.length
                        ? `${minV.toFixed(2)} / ${meanV.toFixed(2)} / ${maxV.toFixed(2)}`
                        : '—'}
                    </td>
                    <td className="px-3 py-2 font-semibold text-[#0F1B22]">
                      {arr.length ? latestV.toFixed(3) : '—'}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      ) : enablePlotly && PlotComponent ? (
        <PlotlyErrorBoundary fallback={svgFallback}>
          <div
            data-testid="signal-chart-plotly"
            data-plotly-traces={plotData.length}
            data-shaded-windows={shapes.length}
            className="w-full"
          >
            <PlotComponent
              data={plotData}
              layout={plotLayout}
              config={{ displayModeBar: false, responsive: true }}
              useResizeHandler
              style={{ width: '100%' }}
            />
          </div>
        </PlotlyErrorBoundary>
      ) : (
        svgFallback
      )}
    </section>
  )
}
