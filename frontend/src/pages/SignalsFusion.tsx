import { useState } from 'react'
import type { Modality } from '../api/types'
import { useTarang } from '../context/TarangContext'
import { ALL_MODALITIES, computeSpectrumBins, MODALITY_META } from '../utils/modalityMeta'
import { GhostChannelPanel } from '../components/signals/GhostChannelPanel'
import { ModalityNegotiationMap } from '../components/signals/ModalityNegotiationMap'
import { SignalDNACard } from '../components/signals/SignalDNACard'
import { RevealScoreboardCard } from '../components/command/RevealScoreboardCard'

export function SignalsFusion() {
  const { isLoading, currentFrame, frameHistory, recoveryStatus, reveals } = useTarang()
  const [selectedModality, setSelectedModality] = useState<Modality>('vibration')
  const [viewTab, setViewTab] = useState<'waveform' | 'spectrum'>('waveform')

  if (isLoading && !currentFrame) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <div key={i} className="tarang-card h-36 animate-pulse" />
          ))}
        </div>
        <div className="tarang-card h-72 animate-pulse" />
      </div>
    )
  }

  if (!currentFrame) {
    return (
      <div className="tarang-card p-8 text-center text-xs font-mono text-[#5B6B75]">
        No signal stream active to inspect. Start a replay run or retry connection.
      </div>
    )
  }

  const samples = currentFrame.signals[selectedModality] ?? []
  const spectrum = computeSpectrumBins(samples)
  const meta = MODALITY_META[selectedModality]

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-lg font-bold text-[#0F1B22]">
          Signals &amp; Dynamic Modality Fusion
        </h2>
        <p className="text-xs text-[#5B6B75]">
          Per-channel Signal DNA telemetry, Bayesian negotiation trajectory, and Ghost Channel reconstruction
        </p>
      </div>

      {/* Top row: 4 Signal DNA Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
        {currentFrame.modalities.map((status) => (
          <SignalDNACard
            key={status.modality}
            status={status}
            samples={currentFrame.signals[status.modality]}
          />
        ))}
      </div>

      {/* Middle 8/4 split: Negotiation Map + Ghost Channel */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-8">
          <ModalityNegotiationMap history={frameHistory} />
        </div>
        <div className="lg:col-span-4 space-y-5">
          <GhostChannelPanel
            modalities={currentFrame.modalities}
            ghost={currentFrame.ghost}
            recovery={recoveryStatus}
          />
        </div>
      </div>

      <RevealScoreboardCard reveals={reveals} />

      {/* Bottom: Waveform & Spectrum Explorer */}
      <section className="tarang-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-[#0F1B22]">
              Modality Waveform &amp; Spectrum Explorer
            </h2>
            <p className="text-xs text-[#5B6B75]">
              Inspect time-series buffer and DFT magnitude spectrum computed from current window samples
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] p-1 gap-1">
              {ALL_MODALITIES.map((mod) => (
                <button
                  key={mod}
                  type="button"
                  onClick={() => setSelectedModality(mod)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                    selectedModality === mod
                      ? 'bg-white text-[#0F1B22] shadow-sm font-semibold'
                      : 'text-[#5B6B75] hover:text-[#0F1B22]'
                  }`}
                >
                  {mod === 'mtconnect' ? 'MTConnect (Context)' : MODALITY_META[mod].shortLabel}
                </button>
              ))}
            </div>

            <div className="inline-flex rounded-lg border border-[#E6E9EC] bg-[#F8FAFC] p-1 gap-1">
              {(['waveform', 'spectrum'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setViewTab(tab)}
                  className={`px-2.5 py-1 rounded-md text-xs font-mono font-medium capitalize ${
                    viewTab === tab
                      ? 'bg-[#0E7C7B] text-white'
                      : 'text-[#5B6B75] hover:text-[#0F1B22]'
                  }`}
                >
                  {tab}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-[#E6E9EC] bg-[#F8FAFC] p-4">
          {samples.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-xs font-mono text-[#5B6B75]">
              No samples available for {meta.label} in current frame.
            </div>
          ) : viewTab === 'waveform' ? (
            <svg viewBox="0 0 720 160" className="w-full h-44" aria-label={`${meta.shortLabel} waveform chart`}>
              {(() => {
                const minV = Math.min(...samples)
                const maxV = Math.max(...samples)
                const span = Math.max(maxV - minV, 1e-4)
                const d = samples
                  .map((v, i) => {
                    const x = samples.length === 1 ? 700 : 10 + (i / (samples.length - 1)) * 700
                    const y = 140 - ((v - minV) / span) * 120
                    return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
                  })
                  .join(' ')
                return (
                  <path
                    d={d}
                    fill="none"
                    stroke={meta.color}
                    strokeWidth="2"
                    strokeDasharray={!meta.isPhysical ? '6 4' : undefined}
                  />
                )
              })()}
            </svg>
          ) : (
            <svg viewBox="0 0 720 160" className="w-full h-44" aria-label={`${meta.shortLabel} spectrum chart`}>
              {(() => {
                const peak = Math.max(...spectrum, 1e-4)
                const barW = 700 / spectrum.length
                return spectrum.map((mag, idx) => {
                  const bh = (mag / peak) * 125
                  return (
                    <rect
                      key={idx}
                      x={10 + idx * barW + 2}
                      y={142 - bh}
                      width={Math.max(4, barW - 4)}
                      height={bh}
                      rx="2"
                      fill={meta.color}
                      fillOpacity="0.85"
                    />
                  )
                })
              })()}
            </svg>
          )}
        </div>
      </section>
    </div>
  )
}
