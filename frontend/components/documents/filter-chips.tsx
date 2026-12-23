'use client'

/**
 * PRD-315 4.11, 4.12: the choices over a list in the Knowledge Base, one of them pressed: which storage the Library
 * shows, and which of Processing's lists. They are not tabs, so the page has one row of tabs.
 */
import type { ReactNode } from 'react'

import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { useIsStudio } from '@/hooks/use-studio-theme'
import { cn } from '@/lib/utils'

export interface FilterChip<Value extends string = string> {
  readonly value: Value
  readonly label: string
  /** Drawn after the label; left out where there is nothing to count, or it is not counted yet. */
  readonly count?: number
  readonly icon?: ReactNode
}

interface FilterChipsProps<Value extends string> {
  /** What the choices are about, for a screen reader. */
  readonly label: string
  readonly chips: ReadonlyArray<FilterChip<Value>>
  readonly value: Value
  readonly onChange: (value: Value) => void
}

/** One choice, as Studio and Classic each draw a filter. */
function Chip({ chip, pressed, studio, onPress }: { chip: FilterChip; pressed: boolean; studio: boolean; onPress: () => void }) {
  const count = chip.count === undefined ? null : chip.count.toLocaleString()
  if (studio) {
    return (
      <button type="button" aria-pressed={pressed} onClick={onPress} className={cn('cc-filter-pill', pressed && 'on', TOUCH_TARGET)}>
        {chip.icon}
        <span>{chip.label}</span>
        {count !== null && <>{' '}<span className="ct">{count}</span></>}
      </button>
    )
  }
  return (
    <Button type="button" size="sm" variant={pressed ? 'default' : 'outline'} aria-pressed={pressed} onClick={onPress} className={cn('gap-1.5', TOUCH_TARGET)}>
      {chip.icon}
      <span>{chip.label}</span>
      {count !== null && <>{' '}<span className="text-xs opacity-70">{count}</span></>}
    </Button>
  )
}

export function FilterChips<Value extends string>({ label, chips, value, onChange }: FilterChipsProps<Value>) {
  const studio = useIsStudio()
  return (
    <div role="group" aria-label={label} className="flex flex-wrap gap-2">
      {chips.map((chip) => (
        <Chip key={chip.value} chip={chip} pressed={chip.value === value} studio={studio} onPress={() => onChange(chip.value)} />
      ))}
    </div>
  )
}
