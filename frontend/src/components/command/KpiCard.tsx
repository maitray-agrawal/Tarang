import type { ReactNode } from 'react'
import type { TarangTermKey } from '../../utils/termDefinitions'
import { InfoIcon } from '../Icons'
import { StatusChip, type UiVariant } from '../StatusChip'
import { TermTooltip } from '../TermTooltip'

export interface KpiCardProps {
  title: string
  value: ReactNode
  subtitle?: ReactNode
  badgeText?: string
  tooltip?: string
  termKey?: TarangTermKey
  variant?: UiVariant
  errorMessage?: string | null
  children?: ReactNode
}

export function KpiCard({
  title,
  value,
  subtitle,
  badgeText,
  tooltip,
  termKey,
  variant = 'healthy',
  errorMessage,
  children,
}: KpiCardProps) {
  if (variant === 'loading') {
    return (
      <div
        data-variant="loading"
        className="tarang-card p-4 h-32 animate-pulse bg-white/80 flex flex-col justify-between"
      >
        <div className="h-3 w-24 rounded bg-[#E6E9EC]" />
        <div className="h-7 w-20 rounded bg-[#E6E9EC]" />
        <div className="h-3 w-32 rounded bg-[#F1F5F9]" />
      </div>
    )
  }

  if (variant === 'empty') {
    return (
      <div
        data-variant="empty"
        className="tarang-card p-4 flex flex-col justify-between bg-[#F8FAFC]"
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-mono uppercase tracking-wider text-[#5B6B75]">
            {title}
          </span>
          <StatusChip variant="empty" />
        </div>
        <div className="my-2 text-lg font-mono font-semibold text-[#5B6B75]">—</div>
        <div className="text-[10px] font-mono text-[#5B6B75]">
          {subtitle ?? 'No telemetry window available'}
        </div>
      </div>
    )
  }

  if (variant === 'error') {
    return (
      <div
        data-variant="error"
        className="tarang-card p-4 border-[#D64545]/45 bg-[#FEF2F2]/60 flex flex-col justify-between"
      >
        <div className="flex items-center justify-between gap-2">
          <span className="text-[11px] font-mono uppercase tracking-wider text-[#991B1B]">
            {title}
          </span>
          <StatusChip variant="error" />
        </div>
        <div className="my-2 text-xs font-mono text-[#991B1B]">
          {errorMessage ?? 'Metric unavailable due to API error.'}
        </div>
      </div>
    )
  }

  const isAbstained = variant === 'abstained'

  return (
    <div
      data-variant={variant}
      className={`tarang-card p-4 flex flex-col justify-between ${
        isAbstained
          ? 'bg-abstained-hatch text-white border-slate-700'
          : variant === 'failed'
            ? 'border-[#D64545]/40'
            : variant === 'degraded'
              ? 'border-[#F5921E]/50'
              : variant === 'recovering'
                ? 'border-[#0E7C7B]'
                : ''
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span
          className={`text-[11px] font-mono uppercase tracking-wider font-medium ${
            isAbstained ? 'text-slate-300' : 'text-[#5B6B75]'
          }`}
        >
          {title}
        </span>

        <div className="flex items-center gap-1.5">
          {termKey ? (
            <TermTooltip term={termKey} light={isAbstained} />
          ) : tooltip ? (
            <span
              title={tooltip}
              aria-label={`${title} definition: ${tooltip}`}
              className={`cursor-help ${isAbstained ? 'text-slate-300' : 'text-[#475569]'}`}
            >
              <InfoIcon className="w-3.5 h-3.5" />
            </span>
          ) : null}
          {badgeText ? (
            <StatusChip variant={variant} label={badgeText} />
          ) : null}
        </div>
      </div>

      <div className="my-2">
        <div
          className={`text-xl font-bold font-mono tracking-tight ${
            isAbstained ? 'text-white' : 'text-[#0F1B22]'
          }`}
        >
          {value}
        </div>
        {children}
      </div>

      {subtitle ? (
        <div
          className={`text-[10px] ${
            isAbstained ? 'text-slate-200' : 'text-[#5B6B75]'
          }`}
        >
          {subtitle}
        </div>
      ) : null}
    </div>
  )
}
