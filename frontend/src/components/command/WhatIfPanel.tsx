import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { postFailure } from '../../api/client'
import type { FaultSpec } from '../../api/types'
import { useTarang } from '../../context/TarangContext'
import { StatusChip, type UiVariant } from '../StatusChip'

export interface WhatIfPanelProps {
  variant?: UiVariant
  errorMessage?: string | null
}

export function WhatIfPanel({
  variant = 'healthy',
  errorMessage,
}: WhatIfPanelProps) {
  const navigate = useNavigate()
  const { isSyntheticDev, setSyntheticScenario, refreshTelemetry, apiError } = useTarang()
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState<boolean>(false)

  if (variant === 'loading') {
    return (
      <section data-variant="loading" className="tarang-card p-5 h-36 animate-pulse bg-white/80" />
    )
  }

  if (variant === 'error') {
    return (
      <section
        data-variant="error"
        className="tarang-card p-5 border-[#D64545]/45 bg-[#FEF2F2]/60 space-y-2"
      >
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#991B1B]">Failure Lab • Quick Injection</h3>
          <StatusChip variant="error" />
        </div>
        <p className="text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Fault injection endpoints unavailable.'}
        </p>
      </section>
    )
  }

  if (variant === 'empty') {
    return (
      <section data-variant="empty" className="tarang-card p-5 bg-[#F8FAFC] space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#0F1B22]">Failure Lab • Quick Injection</h3>
          <StatusChip variant="empty" />
        </div>
        <p className="text-xs font-mono text-[#5B6B75]">
          Start a replay run before injecting seeded faults.
        </p>
      </section>
    )
  }

  const handleQuickFault = async (
    label: string,
    spec: FaultSpec,
    offlineScenario: 'failed' | 'abstained',
  ) => {
    setBusy(true)
    setStatusMessage(null)
    if (isSyntheticDev) {
      setSyntheticScenario(offlineScenario)
      setStatusMessage(`Applied [synthetic_dev] preview: ${label}`)
      setBusy(false)
      return
    }
    try {
      const res = await postFailure(spec)
      await refreshTelemetry()
      setStatusMessage(`Injected fault ${res.fault_id} (${label})`)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Fault injection failed'
      setStatusMessage(msg)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section data-variant={variant} className="tarang-card p-5 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold text-[#0F1B22]">
            Failure Lab • Quick Injection
          </h3>
          <p className="text-xs text-[#5B6B75]">
            Test physical sensor resilience without leaving Command Center
          </p>
        </div>
        <button
          type="button"
          onClick={() => navigate('/failures')}
          className="text-xs font-semibold text-[#0E7C7B] hover:underline"
        >
          Open Lab →
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        <button
          type="button"
          disabled={busy}
          onClick={() =>
            void handleQuickFault(
              'Vibration Dropout',
              {
                modality: 'vibration',
                type: 'dropout',
                severity: 1.0,
                start_s: 0,
                duration_s: 30,
                seed: 42,
              },
              'failed',
            )
          }
          className="px-3 py-2 rounded-lg border border-[#F5921E]/40 bg-[#FFF7ED] hover:bg-[#FFEDD5] text-[#9A3412] text-xs font-semibold text-left"
        >
          Inject Vibration Dropout
          <span className="block text-[10px] font-normal text-[#7C2D12]">
            Tests Ghost Channel continuity
          </span>
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() =>
            void handleQuickFault(
              'Acoustic Saturation',
              {
                modality: 'acoustic',
                type: 'saturation',
                severity: 1.0,
                start_s: 0,
                duration_s: 30,
                seed: 7,
              },
              'abstained',
            )
          }
          className="px-3 py-2 rounded-lg border border-[#D64545]/35 bg-[#FEF2F2] hover:bg-[#FEE2E2] text-[#991B1B] text-xs font-semibold text-left"
        >
          Stress Epistemic Guard
          <span className="block text-[10px] font-normal text-[#7F1D1D]">
            Tests abstention threshold behavior
          </span>
        </button>
      </div>

      {(statusMessage || apiError) && (
        <p className="text-[11px] font-mono text-[#5B6B75]">
          {statusMessage ?? apiError}
        </p>
      )}
    </section>
  )
}
