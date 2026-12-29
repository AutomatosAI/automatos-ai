import type { ReactNode } from 'react'
import { AlertTriangle, Bot, Braces, Clock, MessageSquare, Radio, Repeat, ShieldCheck, User, Zap, type LucideIcon } from 'lucide-react'

import { cn } from '@/lib/utils'
import type { CardKind, LineSort, PictureCard, PictureLine } from '@/types/workflows'
import type { Look } from './looks'
import { Parts } from './parts'

const KINDS: Record<CardKind, { says: string; Icon: LucideIcon; badge?: string; badgeClass?: string; cardAccent?: string }> = {
  agent: { says: 'AI agent', Icon: Bot },
  people: { says: 'A person does this', Icon: User },
  approval: { says: 'Approval', Icon: ShieldCheck },
  check: { says: 'Automatic', Icon: Zap },
  wait: { says: 'Wait', Icon: Clock },
  wait_for_signal: {
    says: 'Wait for signal',
    Icon: Radio,
    badge: 'Signal',
    badgeClass: 'bg-info/15 text-foreground',
    cardAccent: 'border-l-2 border-l-info',
  },
  tell: { says: 'Message', Icon: MessageSquare },
  transform: {
    says: 'Transform',
    Icon: Braces,
    badge: 'Deterministic',
    badgeClass: 'bg-info/15 text-foreground',
    cardAccent: 'border-l-2 border-l-info',
  },
  repeat: {
    says: 'Repeat loop',
    Icon: Repeat,
    badge: 'Retry loop',
    badgeClass: 'bg-warning/15 text-foreground',
    cardAccent: 'border-l-2 border-l-warning',
  },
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
  /** How the step stands in a run, what a change does to it, or whether a case reaches it. */
  look?: Look
  /** Drawn under the card's own words: what the run found, and what it waits for. */
  children?: ReactNode
}

/** One line of a card. On a changed card a new line is marked, and one that is not there any more is crossed out. */
function Line({ line, gone }: { line: PictureLine; gone?: boolean }) {
  const said = <Parts parts={line.parts} />
  return (
    <li className={cn('break-words', LINES[line.sort], line.new && 'rounded-md bg-success/15 px-1.5 py-0.5 text-foreground')}>
      {line.sort === 'danger' && <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-destructive" aria-hidden="true" />}
      {(line.new || gone) && <span className="sr-only">{gone ? 'Before: ' : 'Now: '}</span>}
      {gone ? <del>{said}</del> : <span>{said}</span>}
    </li>
  )
}

function governanceTier(card: PictureCard): { label: string; className: string } {
  if (card.scope_tier === 'write_approved') return { label: 'Write-approval', className: 'bg-warning/15 text-foreground' }
  if (card.scope_tier === 'read_only') return { label: 'Read-only', className: 'bg-info/15 text-foreground' }
  if (card.scope_tier === 'standard') return { label: 'Standard', className: 'bg-muted text-foreground' }
  return card.changes
    ? { label: 'Write-approval', className: 'bg-warning/15 text-foreground' }
    : { label: 'Read-only', className: 'bg-info/15 text-foreground' }
}

/** Track D governance badges for external tool / Composio check cards (PRD-324 US-304). */
function GovernanceBadges({ card }: { card: PictureCard }) {
  if (card.kind !== 'check' || (!card.account && !card.scope_tier)) return null
  const tier = governanceTier(card)
  return (
    <div className="mt-1.5 flex flex-wrap items-center gap-1.5" aria-label="Governance scope">
      <span className={cn('rounded-full px-1.5 py-0.5 text-[10px] font-medium', tier.className)}>
        {tier.label}
      </span>
      {card.account && (
        <span
          aria-label={`Account: ${card.account}`}
          className="rounded-full border border-border bg-muted/50 px-1.5 py-0.5 font-mono text-[10px] text-foreground"
        >
          {card.account}
        </span>
      )}
    </div>
  )
}

export function MapCard({ card, after, look, children }: MapCardProps) {
  const { says, Icon, badge, badgeClass, cardAccent } = KINDS[card.kind]
  return (
    <article
      aria-label={`${card.title}${look ? `: ${look.says}` : ''}`}
      className={cn(
        'w-full rounded-xl border bg-card p-3 text-left text-[13px] leading-snug shadow-sm md:w-72',
        look?.ring ?? 'border-border',
        cardAccent,
      )}
    >
      <div className="flex items-center justify-between gap-2 text-[11px] text-muted-foreground">
        <span className="flex min-w-0 items-center gap-1.5">
          <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="truncate">{says}</span>
          {badge && (
            <span className={cn('shrink-0 rounded-full px-1.5 py-0.5 text-[10px] font-medium', badgeClass)}>
              {badge}
            </span>
          )}
        </span>
        {look && (
          <span className={cn('flex shrink-0 items-center gap-1 rounded-full px-2 py-0.5 font-medium', look.tag)}>
            {look.Icon && <look.Icon className="h-3 w-3" aria-hidden="true" />}
            {look.says}
          </span>
        )}
      </div>
      <h4 className="mt-1 text-sm font-semibold text-foreground">{card.title}</h4>
      <GovernanceBadges card={card} />
      {card.was && card.was.title !== card.title && <p className="text-xs text-muted-foreground"><span className="sr-only">Before: </span><del>{card.was.title}</del></p>}
      {after.length > 0 && <p className="mt-0.5 text-[11px] text-muted-foreground md:sr-only">After {after.join(' and ')}</p>}
      <ul className="mt-1.5 space-y-1 text-muted-foreground">
        {card.was?.lines.map((line, at) => <Line key={`was-${at}`} line={line} gone />)}
        {card.lines.map((line, at) => <Line key={at} line={line} />)}
      </ul>
      {children}
    </article>
  )
}
