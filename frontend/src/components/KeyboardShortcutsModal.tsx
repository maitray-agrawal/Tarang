import { CloseIcon } from './Icons'

export interface KeyboardShortcutsModalProps {
  open: boolean
  onClose: () => void
}

const SHORTCUTS: Array<{ keyLabel: string; description: string }> = [
  { keyLabel: '?', description: 'Toggle this Keyboard Shortcuts help dialog' },
  { keyLabel: 'Space', description: 'Play or pause replay playback' },
  { keyLabel: '← / →', description: 'Step backward or forward by one window frame' },
  { keyLabel: '1 / 2 / 4', description: 'Set replay speed to 1x, 2x, or 4x' },
  { keyLabel: 'T', description: 'Open or close Trust Envelope inspection drawer' },
  { keyLabel: 'G', description: 'Show or hide the Guided Demo walkthrough' },
  { keyLabel: 'Esc', description: 'Close active drawer, dialog, or tooltip' },
]

export function KeyboardShortcutsModal({ open, onClose }: KeyboardShortcutsModalProps) {
  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="fixed inset-0 bg-[#0B2A33]/40 backdrop-blur-[1px]"
        onClick={onClose}
        aria-hidden="true"
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Keyboard Shortcuts"
        className="relative z-10 w-full max-w-md rounded-xl bg-white border border-[#E6E9EC] shadow-2xl p-5 space-y-4"
      >
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-[#0F1B22]">Keyboard Shortcuts</h2>
            <p className="text-xs text-[#475569]">
              Fast replay navigation &amp; panel inspection
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close keyboard shortcuts"
            className="w-8 h-8 rounded-lg border border-[#E6E9EC] hover:bg-[#F8FAFC] flex items-center justify-center text-[#475569]"
          >
            <CloseIcon className="w-4 h-4" />
          </button>
        </div>

        <dl className="divide-y divide-[#E6E9EC] text-xs">
          {SHORTCUTS.map((s) => (
            <div key={s.keyLabel} className="py-2 flex items-center justify-between gap-4">
              <dt>
                <kbd className="px-2 py-1 rounded bg-[#F1F5F9] border border-[#CBD5E1] font-mono font-semibold text-[#0F1B22]">
                  {s.keyLabel}
                </kbd>
              </dt>
              <dd className="text-[#475569] text-right">{s.description}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  )
}
