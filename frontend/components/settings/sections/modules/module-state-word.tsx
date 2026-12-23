'use client'

/**
 * PRD-293 US-406 — a module's state for this workspace, as the list shape draws a state: a dot and the word
 * (the word says it, the dot's colour only supports it), and "Not reviewed" for a package no signing key
 * verified.
 */
import { StateChip } from '@/components/settings/parts/chips'
import { NOT_REVIEWED, STATE_LABELS } from '@/lib/modules/labels'
import type { ModuleRow, ModuleState } from '@/lib/modules/types'
import { cn } from '@/lib/utils'

const DOT_TONES: Readonly<Record<ModuleState, string>> = {
  on: 'bg-success',
  read_only: 'bg-warning',
  off: 'bg-muted-foreground/60',
  not_allowed: 'bg-muted-foreground/60',
  not_present: 'bg-muted-foreground/60',
}

export function ModuleStateWord({ row }: { readonly row: ModuleRow }) {
  return (
    <span className="inline-flex flex-wrap items-center gap-2">
      <span data-testid="module-state" className="inline-flex items-center gap-1.5 whitespace-nowrap text-[12.5px] font-medium text-foreground">
        <span aria-hidden="true" className={cn('h-[7px] w-[7px] rounded-full', DOT_TONES[row.state])} />
        {STATE_LABELS[row.state]}
      </span>
      {!row.reviewed && <StateChip tone="resting" testId="module-not-reviewed">{NOT_REVIEWED}</StateChip>}
    </span>
  )
}
