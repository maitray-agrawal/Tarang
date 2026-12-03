export type UiVariant =
  | 'loading'
  | 'empty'
  | 'error'
  | 'healthy'
  | 'degraded'
  | 'failed'
  | 'recovering'
  | 'abstained'

export type StatusChipVariant = UiVariant | 'observed' | 'inferred' | 'context'

export interface StatusChipProps {
  variant: StatusChipVariant
  label?: string
  className?: string
}

const VARIANT_CONFIG: Record<
  StatusChipVariant,
  { defaultLabel: string; classes: string }
> = {
  loading: {
    defaultLabel: 'LOADING',
    classes: 'bg-[#F1F5F9] text-[#5B6B75] border-[#E6E9EC] animate-pulse',
  },
  empty: {
    defaultLabel: 'EMPTY',
    classes: 'bg-[#F8FAFC] text-[#5B6B75] border-[#E6E9EC]',
  },
  error: {
    defaultLabel: 'ERROR',
    classes: 'bg-[#FEF2F2] text-[#991B1B] border-[#D64545]/40',
  },
  healthy: {
    defaultLabel: 'HEALTHY',
    classes: 'bg-[#D7F2EA] text-[#0A5C5B] border-[#0E7C7B]/30',
  },
  degraded: {
    defaultLabel: 'DEGRADED',
    classes: 'bg-[#FFF7ED] text-[#9A3412] border-[#F5921E]/45',
  },
  failed: {
    defaultLabel: 'FAILED',
    classes: 'bg-[#FEF2F2] text-[#991B1B] border-[#D64545]/45',
  },
  recovering: {
    defaultLabel: 'RECOVERING',
    classes: 'bg-[#F0FDFA] text-[#0A5C5B] border-[#0E7C7B]',
  },
  abstained: {
    defaultLabel: 'ABSTAINED',
    classes: 'bg-abstained-hatch text-white border-slate-700',
  },
  observed: {
    defaultLabel: 'Observed',
    classes: 'bg-[#D7F2EA] text-[#0A5C5B] border-[#0E7C7B]/30',
  },
  inferred: {
    defaultLabel: 'Inferred',
    classes: 'bg-[#FFF7ED] text-[#B45309] border-[#F5921E]/45',
  },
  context: {
    defaultLabel: 'Context',
    classes: 'bg-[#F1F5F9] text-[#5B6B75] border-dashed border-[#7A8791]/60',
  },
}

export function StatusChip({ variant, label, className = '' }: StatusChipProps) {
  const cfg = VARIANT_CONFIG[variant]
  return (
    <span
      data-variant={variant}
      className={`inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-mono font-semibold border ${cfg.classes} ${className}`}
    >
      {label ?? cfg.defaultLabel}
    </span>
  )
}
