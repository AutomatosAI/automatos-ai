import { Check, type LucideIcon } from 'lucide-react'

import type { ChangeState, StepState } from '@/types/workflows'

/** How a card is drawn beyond its own words. The words say it too, so nothing rests on colour alone. */
export interface Look {
  says: string
  ring: string
  tag: string
  Icon?: LucideIcon
}

const QUIET = 'bg-secondary text-muted-foreground'

/** How a step stands in a run. */
export const STATES: Record<StepState | 'ahead', Look> = {
  ahead: { says: 'Not reached yet', ring: 'border-dashed border-border', tag: QUIET },
  working: { says: 'Working', ring: 'border-primary ring-2 ring-primary/30', tag: 'bg-primary/15 text-foreground' },
  waiting: { says: 'Waiting', ring: 'border-warning ring-2 ring-warning/30', tag: 'bg-warning/15 text-foreground' },
  done: { says: 'Done', ring: 'border-success/60', tag: 'bg-success/15 text-foreground', Icon: Check },
  off: { says: 'Skipped', ring: 'border-border opacity-60', tag: QUIET },
  failed: { says: 'Failed', ring: 'border-destructive ring-2 ring-destructive/30', tag: 'bg-destructive/15 text-foreground' },
  stopped: { says: 'Stopped', ring: 'border-border opacity-60', tag: QUIET },
}

/** What a change does to a step. One that stays as it is has no mark. */
export const CHANGES: Record<Exclude<ChangeState, 'same'>, Look> = {
  new: { says: 'New', ring: 'border-success ring-2 ring-success/30', tag: 'bg-success/15 text-foreground' },
  changed: { says: 'Changed', ring: 'border-warning ring-2 ring-warning/30', tag: 'bg-warning/15 text-foreground' },
  gone: { says: 'Removed', ring: 'border-dashed border-destructive/60 opacity-70', tag: 'bg-destructive/15 text-foreground' },
}

export const lookOfChange = (state?: ChangeState): Look | undefined => (state && state !== 'same' ? CHANGES[state] : undefined)

/** Whether a step runs in a case that a person made up. */
export const RUNS: Look = { says: 'Runs', ring: 'border-primary ring-2 ring-primary/30', tag: 'bg-primary/15 text-foreground' }
export const SKIPPED: Look = STATES.off
