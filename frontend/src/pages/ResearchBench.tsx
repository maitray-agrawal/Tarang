import { useEffect, useState } from 'react'
import { ApiHttpError, getExperimentById, getExperiments } from '../api/client'
import type { ExperimentResult } from '../api/types'
import { AblationBarChart } from '../components/bench/AblationBarChart'
import { CalibrationReliabilityPanel } from '../components/bench/CalibrationReliabilityPanel'
import { ExperimentsTable } from '../components/bench/ExperimentsTable'
import { RiskCoverageChart } from '../components/bench/RiskCoverageChart'

export function ResearchBench() {
  const [experiments, setExperiments] = useState<ExperimentResult[]>([])
  const [selectedId, setSelectedId] = useState<string>('')
  const [detailById, setDetailById] = useState<Record<string, ExperimentResult>>({})
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)
  const [reloadToken, setReloadToken] = useState<number>(0)

  useEffect(() => {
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
  }, [reloadToken])

  useEffect(() => {
    if (!selectedId) return
    let cancelled = false
    getExperimentById(selectedId)
      .then((detail) => {
        if (cancelled) return
        setDetailById((prev) => ({ ...prev, [selectedId]: detail }))
      })
      .catch(() => {
        // Retain summary artifact cleanly if per-id detail endpoint is unpopulated
      })
    return () => {
      cancelled = true
    }
  }, [selectedId])

  const handleRetry = () => {
    setLoading(true)
    setError(null)
    setReloadToken((n) => n + 1)
  }

  const activeDetail =
    (selectedId ? detailById[selectedId] : undefined) ??
    experiments.find((e) => e.id === selectedId) ??
    experiments[0] ??
    null

  if (loading) {
    return (
      <div data-testid="research-bench-loading" className="space-y-4">
        <div className="tarang-card h-16 animate-pulse" />
        <div className="tarang-card h-64 animate-pulse" />
      </div>
    )
  }

  if (error) {
    return (
      <div className="tarang-card p-6 border-[#D64545]/40 bg-[#FEF2F2] space-y-3">
        <h2 className="text-base font-bold text-[#991B1B]">
          Stored Experiment Artifacts Unavailable
        </h2>
        <p className="text-xs font-mono text-[#991B1B]">{error}</p>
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

  if (experiments.length === 0 || !activeDetail) {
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
            Multi-seed evaluation of epistemic uncertainty, calibration error, and selective abstention
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[#5B6B75]">
          <span className="px-2.5 py-1 rounded-md bg-white border border-[#E6E9EC]">
            Config Hash: <strong className="text-[#0F1B22]">{activeDetail.config_hash}</strong>
          </span>
          <span className="px-2.5 py-1 rounded-md bg-white border border-[#E6E9EC]">
            Seeds: <strong className="text-[#0F1B22]">{activeDetail.seeds}</strong>
          </span>
        </div>
      </div>

      <div
        role="tablist"
        aria-label="Experiment Selector"
        className="flex flex-wrap items-center gap-2"
      >
        {experiments.map((exp) => {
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
        <ExperimentsTable rows={activeDetail.rows} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <RiskCoverageChart curves={activeDetail.risk_coverage} />
        <CalibrationReliabilityPanel rows={activeDetail.rows} />
        <AblationBarChart rows={activeDetail.rows} />
      </div>

      <footer className="pt-2 pb-4 text-center text-[11px] font-mono text-[#5B6B75]">
        Generated from stored experiment artifacts; config hash ({activeDetail.config_hash}) and seeds ({activeDetail.seeds}) shown · Created {activeDetail.created_at}.
      </footer>
    </div>
  )
}
