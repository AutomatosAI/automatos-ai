'use client'

/**
 * PRD-287 §4.4 — the popup's filters, each a pill that runs on the server: what the model accepts,
 * what it can do, who pays, and only what can run now. One choice a row; pressing the chosen pill
 * clears it. A pressed pill says so with a tick and `aria-pressed`, not by colour alone.
 */
import { Check } from 'lucide-react'

import { cn } from '@/lib/utils'
import {
  ACCEPTS_LABEL, ACCEPTS_OPTIONS, CAN_LABEL, CAN_OPTIONS, CAN_RUN_NOW, FILTERS_LABEL, WHO_PAYS_LABEL, WHO_PAYS_LABELS,
} from './model-copy'
import type { AbilityFilter, AcceptsFilter, CatalogFilters, WhoPays } from './model-types'

interface PillProps {
  label: string
  pressed: boolean
  onPress: () => void
}

function Pill({ label, pressed, onPress }: PillProps) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      onClick={onPress}
      className={cn(
        'inline-flex items-center gap-1 rounded-full border px-3 py-1 text-xs transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
        pressed
          ? 'border-primary bg-primary text-primary-foreground'
          : 'border-border/30 bg-secondary/20 text-muted-foreground hover:border-primary/40 hover:text-foreground',
      )}
    >
      {pressed && <Check className="h-3 w-3" aria-hidden="true" />}
      {label}
    </button>
  )
}

interface PillRowProps<T extends string> {
  label: string
  options: ReadonlyArray<readonly [string, string]>
  value: T | null
  onChange: (value: T | null) => void
}

function PillRow<T extends string>({ label, options, value, onChange }: PillRowProps<T>) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-2">
      <span className="w-20 shrink-0 text-xs text-muted-foreground">{label}</span>
      {options.map(([option, optionLabel]) => (
        <Pill
          key={option}
          label={optionLabel}
          pressed={value === option}
          onPress={() => onChange(value === option ? null : (option as T))}
        />
      ))}
    </div>
  )
}

export interface CatalogFiltersBarProps {
  filters: CatalogFilters
  onChange: (filters: CatalogFilters) => void
  /** The ways this workspace pays, from the providers block; the row is drawn when there are two or more. */
  whoPays: readonly string[]
}

export function CatalogFiltersBar({ filters, onChange, whoPays }: CatalogFiltersBarProps) {
  const payOptions = whoPays.map((word) => [word, WHO_PAYS_LABELS[word] ?? word] as const)
  return (
    <div role="group" aria-label={FILTERS_LABEL} className="space-y-2">
      <PillRow<AcceptsFilter> label={ACCEPTS_LABEL} options={ACCEPTS_OPTIONS} value={filters.accepts}
        onChange={(accepts) => onChange({ ...filters, accepts })} />
      <PillRow<AbilityFilter> label={CAN_LABEL} options={CAN_OPTIONS} value={filters.can}
        onChange={(can) => onChange({ ...filters, can })} />
      {payOptions.length > 1 && (
        <PillRow<WhoPays> label={WHO_PAYS_LABEL} options={payOptions} value={filters.whoPays}
          onChange={(paying) => onChange({ ...filters, whoPays: paying })} />
      )}
      <div className="flex flex-wrap items-center gap-2">
        <span className="w-20 shrink-0" aria-hidden="true" />
        <Pill label={CAN_RUN_NOW} pressed={filters.callableOnly}
          onPress={() => onChange({ ...filters, callableOnly: !filters.callableOnly })} />
      </div>
    </div>
  )
}
