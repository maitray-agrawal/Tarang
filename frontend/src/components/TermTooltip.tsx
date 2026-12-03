import { useId, useState } from 'react'
import { TERM_DEFINITIONS, type TarangTermKey } from '../utils/termDefinitions'
import { InfoIcon } from './Icons'

export interface TermTooltipProps {
  term: TarangTermKey
  className?: string
  light?: boolean
  ariaLabel?: string
}

/**
 * Keyboard- and screen-reader-accessible term tooltip button.
 * Renders a native <button> with aria-describedby popover on focus/hover and native title fallback.
 */
export function TermTooltip({
  term,
  className = '',
  light = false,
  ariaLabel,
}: TermTooltipProps) {
  const [open, setOpen] = useState(false)
  const tooltipId = useId()
  const def = TERM_DEFINITIONS[term]

  return (
    <span className={`relative inline-flex items-center ${className}`}>
      <button
        type="button"
        aria-label={ariaLabel ?? `${def.label} definition`}
        aria-describedby={open ? tooltipId : undefined}
        title={def.shortText}
        onClick={() => setOpen((o) => !o)}
        onMouseEnter={() => setOpen(true)}
        onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') setOpen(false)
        }}
        className={`inline-flex items-center justify-center w-4 h-4 rounded-full focus-visible:outline-2 ${
          light
            ? 'text-slate-200 hover:text-white'
            : 'text-[#475569] hover:text-[#0E7C7B]'
        }`}
      >
        <InfoIcon className="w-3 h-3" />
      </button>
      {open ? (
        <span
          id={tooltipId}
          role="tooltip"
          className="absolute bottom-full left-1/2 -translate-x-1/2 mb-1.5 z-50 w-60 rounded-lg bg-[#0B2A33] text-white p-2.5 text-[11px] font-sans font-normal leading-snug shadow-lg border border-white/15 pointer-events-none text-left"
        >
          <span className="block font-semibold text-[#98F2F0] mb-0.5">{def.label}</span>
          {def.shortText}
        </span>
      ) : null}
    </span>
  )
}
