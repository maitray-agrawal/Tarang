import { CheckCircleIcon, CloseIcon, ShieldIcon } from '../Icons'

export type GuidedStepNumber = 1 | 2 | 3 | 4

interface GuidedStepDef {
  step: GuidedStepNumber
  title: string
  explanation: string
}

const GUIDED_DEMO_STEPS: readonly GuidedStepDef[] = [
  {
    step: 1,
    title: 'Normal replay',
    explanation: 'Watch all 3 physical sensors stream synchronized 100 Hz replay windows.',
  },
  {
    step: 2,
    title: 'Inject a vibration failure',
    explanation: 'Simulate a triaxial vibration sensor dropout using the fault injector.',
  },
  {
    step: 3,
    title: 'Watch the system react',
    explanation: 'See vibration weight drop, surviving sensors rebalance, and abstention guard activate.',
  },
  {
    step: 4,
    title: 'Reconnect and recover',
    explanation: 'Restore the failed vibration sensor via the recovery handshake and verify return to normal.',
  },
] as const

export interface GuidedDemoPanelProps {
  currentStep: GuidedStepNumber
  dismissed: boolean
  busy?: boolean
  activeAction?: 'inject' | 'reconnect' | null
  readOnlyMobile?: boolean
  onSelectStep: (step: GuidedStepNumber) => void
  onInjectVibrationFailure: () => Promise<void> | void
  onReconnectAndRecover: () => Promise<void> | void
  onDismiss: () => void
  onRestartGuide: () => void
}

export function GuidedDemoPanel({
  currentStep,
  dismissed,
  busy = false,
  activeAction = null,
  readOnlyMobile = false,
  onSelectStep,
  onInjectVibrationFailure,
  onReconnectAndRecover,
  onDismiss,
  onRestartGuide,
}: GuidedDemoPanelProps) {
  if (dismissed) {
    return (
      <div className="flex items-center justify-end">
        <button
          type="button"
          onClick={onRestartGuide}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#0E7C7B]/35 bg-[#F0FDFA] hover:bg-[#D7F2EA] text-[#0A5C5B] text-xs font-semibold"
        >
          <ShieldIcon className="w-3.5 h-3.5" />
          <span>Try a sensor failure (Guided Demo)</span>
        </button>
      </div>
    )
  }

  return (
    <section
      aria-label="Try a sensor failure guided demo"
      data-testid="guided-demo-panel"
      className="tarang-card p-4 border-[#0E7C7B]/35 bg-white space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="px-2 py-0.5 rounded-full bg-[#0E7C7B] text-white text-[10px] font-mono font-bold uppercase tracking-wider">
            Guided Demo
          </span>
          <h2 className="text-sm font-bold text-[#0F1B22]">Try a sensor failure</h2>
          <span className="text-xs text-[#475569]">Step {currentStep} of 4</span>
        </div>

        <div className="flex items-center gap-2">
          {readOnlyMobile && (
            <span className="px-2 py-0.5 rounded bg-[#F1F5F9] text-[#475569] font-mono text-[10px]">
              Read-only on mobile
            </span>
          )}
          <button
            type="button"
            onClick={onDismiss}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md border border-[#E6E9EC] bg-[#F8FAFC] hover:bg-[#F1F5F9] text-[#0F1B22] text-xs font-medium"
          >
            <CloseIcon className="w-3 h-3" />
            <span>Skip guided demo</span>
          </button>
        </div>
      </div>

      <ol className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-2.5">
        {GUIDED_DEMO_STEPS.map((item) => {
          const isCurrent = currentStep === item.step
          const isCompleted = currentStep > item.step
          return (
            <li
              key={item.step}
              aria-current={isCurrent ? 'step' : undefined}
              className={`rounded-xl border p-3 flex flex-col justify-between gap-2 transition-colors ${
                isCurrent
                  ? 'border-[#0E7C7B] bg-[#F0FDFA] ring-1 ring-[#0E7C7B]/30'
                  : isCompleted
                    ? 'border-[#0E7C7B]/30 bg-[#F8FAFC]'
                    : 'border-[#E6E9EC] bg-white'
              }`}
            >
              <div>
                <div className="flex items-center justify-between gap-2 text-xs font-mono">
                  <span
                    className={`font-bold ${
                      isCurrent ? 'text-[#0A5C5B]' : 'text-[#475569]'
                    }`}
                  >
                    Step {item.step}
                  </span>
                  {isCompleted ? (
                    <span className="inline-flex items-center gap-1 text-[#0A5C5B] text-[10px] font-semibold">
                      <CheckCircleIcon className="w-3 h-3" />
                      Done
                    </span>
                  ) : isCurrent ? (
                    <span className="px-1.5 py-0.5 rounded bg-[#0E7C7B] text-white text-[10px] font-semibold">
                      Active
                    </span>
                  ) : null}
                </div>
                <div className="text-xs font-bold text-[#0F1B22] mt-1">{item.title}</div>
                <p className="text-[11px] text-[#475569] mt-0.5 leading-snug">
                  {item.explanation}
                </p>
              </div>

              <div className="pt-1 flex flex-wrap gap-1.5">
                {item.step === 1 && isCurrent && !readOnlyMobile ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onSelectStep(2)}
                    className="px-2.5 py-1 rounded-md bg-[#0B2A33] hover:bg-[#081F26] text-white text-[11px] font-semibold disabled:opacity-50"
                  >
                    Next: Fault Setup
                  </button>
                ) : null}

                {item.step === 2 && !readOnlyMobile ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void onInjectVibrationFailure()}
                    className="px-2.5 py-1 rounded-md bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-[11px] font-semibold disabled:opacity-50"
                  >
                    {activeAction === 'inject' ? 'Injecting...' : 'Inject Vibration Failure'}
                  </button>
                ) : null}

                {item.step === 3 && isCurrent && !readOnlyMobile ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => onSelectStep(4)}
                    className="px-2.5 py-1 rounded-md bg-[#0B2A33] hover:bg-[#081F26] text-white text-[11px] font-semibold disabled:opacity-50"
                  >
                    Next: Recovery
                  </button>
                ) : null}

                {item.step === 4 && !readOnlyMobile ? (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void onReconnectAndRecover()}
                    className="px-2.5 py-1 rounded-md bg-[#0E7C7B] hover:bg-[#0A5C5B] text-white text-[11px] font-semibold disabled:opacity-50"
                  >
                    {activeAction === 'reconnect' ? 'Reconnecting...' : 'Reconnect & Recover'}
                  </button>
                ) : null}
              </div>
            </li>
          )
        })}
      </ol>
    </section>
  )
}
