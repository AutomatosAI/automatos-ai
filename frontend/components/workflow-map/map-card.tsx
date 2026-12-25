import type { ReactNode } from 'react'
import { AlertTriangle, Bot, Check, Clock, ShieldCheck, User, Zap, type LucideIcon } from 'lucide-react'

import { cn } from '@/lib/utils'
import type { CardKind, LineSort, PictureCard, StepState } from '@/types/workflows'
import { Parts } from './parts'

const KINDS: Record<CardKind, { says: string; Icon: LucideIcon }> = {
  agent: { says: 'AI agent', Icon: Bot },
  people: { says: 'A person does this', Icon: User },
  approval: { says: 'Approval', Icon: ShieldCheck },
  check: { says: 'Automatic', Icon: Zap },
  wait: { says: 'Wait', Icon: Clock },
}

/** How a step looks in a run. The words say it too, so nothing rests on colour alone. */
export const STATES: Record<StepState | 'ahead', { says: string; ring: string; tag: string }> = {
  ahead: { says: 'Not reached yet', ring: 'border-dashed border-border', tag: 'bg-secondary text-muted-foreground' },
  working: { says: 'Working', ring: 'border-primary ring-2 ring-primary/30', tag: 'bg-primary/15 text-foreground' },
  waiting: { says: 'Waiting', ring: 'border-warning ring-2 ring-warning/30', tag: 'bg-warning/15 text-foreground' },
  done: { says: 'Done', ring: 'border-success/60', tag: 'bg-success/15 text-foreground' },
  off: { says: 'Skipped', ring: 'border-border opacity-60', tag: 'bg-secondary text-muted-foreground' },
  failed: { says: 'Failed', ring: 'border-destructive ring-2 ring-destructive/30', tag: 'bg-destructive/15 text-foreground' },
  stopped: { says: 'Stopped', ring: 'border-border opacity-60', tag: 'bg-secondary text-muted-foreground' },
}

const LINES: Partial<Record<LineSort, string>> = {
  who: 'font-medium text-foreground',
  yes: 'font-medium text-foreground',
  when: 'rounded-md bg-warning/10 px-2 py-1 text-foreground',
  acts: 'text-foreground',
  danger: 'flex items-start gap-1.5 rounded-md bg-destructive/10 px-2 py-1 font-medium text-foreground',
}

export interface MapCardProps {
  card: PictureCard
  /** The titles of the steps it comes after. The arrows show it where there is room for them. */
  after: string[]
  /** Set in a run: how the step stands. */
  state?: StepState | 'ahead'
  /** Drawn under the card's own words: what the run found, and what it waits for. */
  children?: ReactNode
}

export function MapCard({ card, after, state, children }: MapCardProps) {
  const { says, Icon } = KINDS[card.kind]
  const look = state && STATES[state]
  return (
    <article
      aria-label={`${card.title}${look ? `: ${look.says}` : ''}`}
      className={cn('w-full rounded-xl border bg-card p-3 text-left text-[13px] leading-snug shadow-sm md:w-72', look?.ring ?? 'border-border')}
    >
      <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
        <span className="flex items-center gap-1.5">
          <Icon className="h-3.5 w-3.5" aria-hidden="true" />
          {says}
        </span>
        {look && (
          <span className={cn('flex items-center gap-1 rounded-full px-2 py-0.5 font-medium', look.tag)}>
            {state === 'done' && <Check className="h-3 w-3" aria-hidden="true" />}
            {look.says}
          </span>
        )}
      </div>
      <h4 className="mt-1 text-sm font-semibold text-foreground">{card.title}</h4>
      {after.length > 0 && <p className="mt-0.5 text-[11px] text-muted-foreground md:sr-only">After {after.join(' and ')}</p>}
      <ul className="mt-1.5 space-y-1 text-muted-foreground">
        {card.lines.map((line, at) => (
          <li key={at} className={cn('break-words', LINES[line.sort])}>
            {line.sort === 'danger' && <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-destructive" aria-hidden="true" />}
            <span>
              <Parts parts={line.parts} />
            </span>
          </li>
        ))}
      </ul>
      {children}
    </article>
  )
}
