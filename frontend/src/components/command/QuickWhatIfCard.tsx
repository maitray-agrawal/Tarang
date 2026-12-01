import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { postFailure } from '../../api/client'
import type { FaultSpec } from '../../api/types'
import { useTarang } from '../../context/TarangContext'

export function QuickWhatIfCard() {
  const navigate = useNavigate()
  const { isSyntheticDev, setSyntheticScenario, apiError } = useTarang()
  const [statusMessage, setStatusMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState<boolean>(false)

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
      setStatusMessage(`Injected fault ${res.fault_id} (${label})`)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Fault injection failed'
      setStatusMessage(msg)
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="tarang-card p-5 space-y-3">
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
          className="px-3 py-2 rounded-lg border border-[#F5921E]/40 bg-[#FFF7ED] hover:bg-[#FFEDD5] text-[#B45309] text-xs font-semibold text-left"
        >
          Inject Vibration Dropout
          <span className="block text-[10px] font-normal opacity-80">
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
                severity: 0.9,
                start_s: 0,
                duration_s: 30,
                seed: 7,
              },
              'abstained',
            )
          }
          className="px-3 py-2 rounded-lg border border-[#D64545]/35 bg-[#FEF2F2] hover:bg-[#FEE2E2] text-[#D64545] text-xs font-semibold text-left"
        >
          Stress Epistemic Guard
          <span className="block text-[10px] font-normal opacity-80">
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
