import { useEffect, useMemo, useState } from 'react'
import { ApiHttpError, getExperimentById, getExperiments } from '../api/client'
import type { ExperimentResult } from '../api/types'
import { AblationBarChart } from '../components/bench/AblationBarChart'
import { CalibrationReliabilityPanel } from '../components/bench/CalibrationReliabilityPanel'
import { ExperimentsTable } from '../components/bench/ExperimentsTable'
import { RiskCoverageChart } from '../components/bench/RiskCoverageChart'
import { TermTooltip } from '../components/TermTooltip'
import { useTarang } from '../context/TarangContext'

type EvaluationSplit = 'dev' | 'test' | 'loro'

const SPLIT_TABS: ReadonlyArray<{ id: EvaluationSplit; label: string }> = [
  { id: 'dev', label: 'DEV Splits' },
  { id: 'test', label: 'Test (Frozen)' },
  { id: 'loro', label: 'Leave-One-Run-Out' },
]

function classifyExperimentSplit(exp: ExperimentResult): EvaluationSplit {
  const haystack = `${exp.id} ${exp.name}`.toLowerCase()
  if (haystack.includes('loro') || haystack.includes('leave-one-run-out')) return 'loro'
  if (haystack.includes('(test)') || haystack.includes('frozen test')) return 'test'
  return 'dev'
}

export function ResearchBench() {
  const { isOfflineRecording, offlineExperiments } = useTarang()
  const [experiments, setExperiments] = useState<ExperimentResult[]>([])
  const [activeSplit, setActiveSplit] = useState<EvaluationSplit>('dev')
  const [selectedId, setSelectedId] = useState<string>('')
  const [detailById, setDetailById] = useState<Record<string, ExperimentResult>>({})
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [reloadToken, setReloadToken] = useState<number>(0)

  const useOfflineExps = isOfflineRecording && offlineExperiments.length > 0

  useEffect(() => {
    if (useOfflineExps) {
      return
    }

    let cancelled = false
    getExperiments()
      .then((list) => {
        if (cancelled) return
        setExperiments(list)
        setError(null)
        if (list.length > 0) {
          setSelectedId((cur) => cur || list[0].id)
        }
      })
      .catch((err) => {
        if (cancelled) return
        if (offlineExperiments.length > 0) {
          setExperiments(offlineExperiments)
          setSelectedId((cur) => cur || offlineExperiments[0].id)
          setError(null)
          return
        }
        if (
          err instanceof ApiHttpError &&
          (err.status === 404 || err.status === 501)
        ) {
          setExperiments([])
          setError(null)
          return
        }
        setError(
          err instanceof Error
            ? err.message
            : 'Failed to load stored experiment artifacts from /api/experiments.',
        )
        setExperiments([])
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [offlineExperiments, reloadToken, useOfflineExps])

  const effectiveExperiments = useMemo(
    () => (useOfflineExps ? offlineExperiments : experiments),
    [experiments, offlineExperiments, useOfflineExps],
  )
  const effectiveLoading = useOfflineExps ? false : loading
  const effectiveError = useOfflineExps ? null : error

  const splitExperiments = effectiveExperiments.filter(
    (exp) => classifyExperimentSplit(exp) === activeSplit,
  )

  const summaryMatch =
    splitExperiments.find((e) => e.id === selectedId) ?? splitExperiments[0] ?? null

  useEffect(() => {
    if (
      !summaryMatch ||
      isOfflineRecording ||
      summaryMatch.rows.length > 0 ||
      detailById[summaryMatch.id]
    ) {
      return
    }
    let cancelled = false
    getExperimentById(summaryMatch.id)
      .then((detail) => {
        if (cancelled) return
        setDetailById((prev) => ({ ...prev, [summaryMatch.id]: detail }))
      })
      .catch(() => {
        // Retain summary artifact cleanly without console noise
      })
    return () => {
      cancelled = true
    }
  }, [detailById, isOfflineRecording, summaryMatch])

  const handleRetry = () => {
    setLoading(true)
    setError(null)
    setReloadToken((n) => n + 1)
  }

  const activeDetail =
    (summaryMatch ? detailById[summaryMatch.id] ?? summaryMatch : null)

  if (effectiveLoading) {
    return (
      <div data-testid="research-bench-loading" className="space-y-4">
        <div className="tarang-card h-16 animate-pulse" />
        <div className="tarang-card h-64 animate-pulse" />
      </div>
    )
  }

  if (effectiveError) {
    return (
      <div className="tarang-card p-6 border-[#D64545]/40 bg-[#FEF2F2] space-y-3">
        <h2 className="text-base font-bold text-[#991B1B]">
          Stored Experiment Artifacts Unavailable
        </h2>
        <p className="text-xs font-mono text-[#991B1B]">{effectiveError}</p>
        <p className="text-xs text-[#7F1D1D]">
          Research Bench renders strictly from stored artifacts returned by GET /api/experiments and never fabricates benchmark scores.
        </p>
        <button
          type="button"
          onClick={handleRetry}
          className="px-3 py-1.5 rounded-lg bg-[#D64545] text-white text-xs font-semibold hover:bg-[#B91C1C]"
        >
          Retry Artifacts Fetch
        </button>
      </div>
    )
  }

  if (effectiveExperiments.length === 0) {
    return (
      <div className="tarang-card p-8 text-center space-y-2">
        <h2 className="text-base font-bold text-[#0F1B22]">
          No stored experiment results yet
        </h2>
        <p className="text-xs font-mono text-[#5B6B75]">
          Run E1–E7 evaluation pipelines to populate /api/experiments before viewing benchmark results.
        </p>
      </div>
    )
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-[#0F1B22]">
            Empirical Benchmark Suite (E1–E7)
          </h2>
          <p className="text-xs text-[#5B6B75]">
            Multi-seed evaluation vs random nulls, calibration error, and selective abstention strictly from /api/experiments
          </p>
          <p
            data-testid="bench-calibration-caveat"
            className="mt-1.5 inline-flex items-center gap-1.5 rounded-lg bg-[#FFF7ED] border border-[#F5921E]/40 px-2.5 py-1 text-[11px] text-[#9A3412]"
          >
            <span>
              Calibration reaches the uniform-predictor level because cross-run signal is weak; confidence cannot rank errors; abstention is driven by sensor health.
            </span>
            <TermTooltip term="calibrationCaveat" ariaLabel="Near-Uniform Calibration Caveat tooltip" />
          </p>
        </div>

        {activeDetail && (
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[#5B6B75]">
            <span className="px-2.5 py-1 rounded-md bg-white border border-[#E6E9EC]">
              Config Hash: <strong className="text-[#0F1B22]">{activeDetail.config_hash}</strong>
            </span>
            <span className="px-2.5 py-1 rounded-md bg-white border border-[#E6E9EC]">
              Seeds: <strong className="text-[#0F1B22]">{activeDetail.seeds}</strong>
            </span>
          </div>
        )}
      </div>

      {/* Evaluation Split Tabs: DEV / Test (Frozen) / Leave-One-Run-Out */}
      <div
        role="tablist"
        aria-label="Evaluation split"
        className="inline-flex flex-wrap items-center gap-1 p-1 rounded-xl bg-white border border-[#E6E9EC]"
      >
        {SPLIT_TABS.map((tab) => {
          const active = activeSplit === tab.id
          const count = effectiveExperiments.filter((e) => classifyExperimentSplit(e) === tab.id).length
          return (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setActiveSplit(tab.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-mono transition-colors ${
                active
                  ? 'bg-[#0E7C7B] text-white font-semibold'
                  : 'text-[#475569] hover:bg-[#F8FAFC]'
              }`}
            >
              {tab.label} ({count})
            </button>
          )
        })}
      </div>

      {!activeDetail ? (
        <div
          data-testid="bench-split-empty"
          className="tarang-card p-8 text-center space-y-2 bg-[#F8FAFC]"
        >
          <h3 className="text-sm font-bold text-[#0F1B22]">
            No stored {activeSplit === 'test' ? 'frozen test' : 'leave-one-run-out'} results returned by /api/experiments yet
          </h3>
          <p className="text-xs font-mono text-[#5B6B75]">
            {activeSplit === 'test'
              ? 'Frozen held-out test evaluation (dataset4, dataset5) runs once after FREEZE-GATE approval; every table number comes strictly from the API.'
              : 'Per-run Leave-One-Run-Out tables are not yet published on /api/experiments (metrics are never fabricated client-side).'}
          </p>
        </div>
      ) : (
        <>
          <div
            role="tablist"
            aria-label="Experiment Selector"
            className="flex flex-wrap items-center gap-2"
          >
            {splitExperiments.map((exp) => {
              const active = exp.id === activeDetail.id
              return (
                <button
                  key={exp.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setSelectedId(exp.id)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition-colors ${
                    active
                      ? 'bg-[#0B2A33] text-white border-[#0B2A33] font-semibold'
                      : 'bg-white text-[#0F1B22] border-[#E6E9EC] hover:bg-[#F8FAFC]'
                  }`}
                >
                  {exp.id} · {exp.name}
                </button>
              )
            })}
          </div>

          <div>
            <h3 className="text-sm font-bold text-[#0F1B22] mb-2.5">
              Experiment {activeDetail.id} Results — {activeDetail.name}
            </h3>
            <ExperimentsTable rows={activeDetail.rows} seeds={activeDetail.seeds} />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <RiskCoverageChart curves={activeDetail.risk_coverage} />
            <CalibrationReliabilityPanel rows={activeDetail.rows} />
            <AblationBarChart rows={activeDetail.rows} />
          </div>

          <footer className="pt-2 pb-4 text-center text-[11px] font-mono text-[#5B6B75]">
            Generated from stored experiment artifacts; config hash ({activeDetail.config_hash}) and seeds ({activeDetail.seeds}) shown · Created {activeDetail.created_at}.
          </footer>
        </>
      )}
    </div>
  )
}
