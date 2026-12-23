'use client'

/**
 * "Start something" (PRD-315 4.8): one slim row above the Assignments tabs, so
 * a tab sits right on the list it changes. The same four things to start as the
 * cards it replaces, in both styles. On a phone the four are two rows of two.
 */

import { BookMarked, Lightbulb, Orbit, Zap, type LucideIcon } from 'lucide-react'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { cn } from '@/lib/utils'

export type StartType = 'mission' | 'playbook' | 'plan' | 'task'

interface StartDef {
  id: StartType
  label: string
  /** Beside the label where there is room. */
  hint: string
  /** What it is for, on hover and for a screen reader. */
  desc: string
  Icon: LucideIcon
}

export const START_TYPES: ReadonlyArray<StartDef> = [
  {
    id: 'mission',
    label: 'Mission',
    hint: 'A team of agents',
    desc: 'Big work that needs more than one head. A team of agents shares it.',
    Icon: Orbit,
  },
  {
    id: 'playbook',
    label: 'Playbook',
    hint: 'A routine to repeat',
    desc: 'Steps you run again and again, by hand or on a schedule.',
    Icon: BookMarked,
  },
  {
    id: 'plan',
    label: 'Plan',
    hint: 'Shape it with Auto',
    desc: 'Work out the steps with Auto before anything starts.',
    Icon: Lightbulb,
  },
  {
    id: 'task',
    label: 'Task',
    hint: 'One agent, one job',
    desc: 'One quick job for one agent.',
    Icon: Zap,
  },
]

/** Plan is a conversation with Auto, not a form. */
export const PLAN_HREF = '/chat?mode=plan&from=assignments'

const BUTTON = cn(
  'flex h-10 min-w-0 items-center gap-2 rounded-lg border border-border bg-card px-3 text-left text-[13px]',
  'transition-colors hover:border-primary/50 focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/40',
  TOUCH_TARGET,
)

export function StartSomething({ onPick }: { onPick: (type: StartType) => void }) {
  return (
    <section
      aria-label="Start something"
      className="flex shrink-0 flex-col gap-2 lg:flex-row lg:items-center lg:gap-4"
    >
      <h2 className="shrink-0 text-sm font-medium text-foreground">Start something</h2>
      <div className="grid min-w-0 flex-1 grid-cols-2 gap-2 md:grid-cols-4">
        {START_TYPES.map(({ id, label, hint, desc, Icon }) => (
          <button key={id} type="button" aria-label={label} title={desc} className={BUTTON} onClick={() => onPick(id)}>
            <Icon className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
            <span className="font-medium text-foreground">{label}</span>
            <span className="truncate text-xs text-muted-foreground max-xl:hidden">{hint}</span>
          </button>
        ))}
      </div>
    </section>
  )
}
