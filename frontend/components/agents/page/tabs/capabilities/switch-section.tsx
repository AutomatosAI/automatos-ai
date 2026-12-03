'use client'

/** PRD-290 §4.3 — a titled list of switches: its count, its lead, the popup's token estimate, and its states. */
import { Coins } from 'lucide-react'
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { LOADING, RETRY, assignedCount, tokenEstimate } from './capabilities-copy'
import type { SwitchListRead } from './use-switch-list'

export interface SwitchSectionProps<R, K> {
  readonly title: string
  readonly lead: string
  readonly list: SwitchListRead<R, K>
  count(rows: number): string
  /** The tokens of the rows that are on. */
  tokens(rows: readonly R[], on: ReadonlySet<K>): number
  readonly failedText: string
  readonly empty: ReactNode
  onRetry(): void
  children(rows: readonly R[], on: ReadonlySet<K>): ReactNode
}

function Estimate({ tokens, assigned }: { tokens: number; assigned: number }) {
  if (assigned === 0) return null
  return (
    <div className="flex items-center gap-2" data-testid="capability-estimate">
      <Badge variant="secondary" className="text-xs">
        <Coins className="mr-1 h-3 w-3" aria-hidden="true" />
        {tokenEstimate(tokens)}
      </Badge>
      <Badge variant="outline" className="text-xs">{assignedCount(assigned)}</Badge>
    </div>
  )
}

function Body<R, K>({ list, failedText, empty, onRetry, children }: SwitchSectionProps<R, K>) {
  if (list.state === 'loading') return <p role="status" className="text-sm text-muted-foreground">{LOADING}</p>
  if (list.state === 'failed') {
    return (
      <div className="flex flex-col items-start gap-2">
        <p role="alert" className="text-sm text-destructive">{failedText}</p>
        <Button type="button" variant="outline" size="sm" onClick={onRetry}>{RETRY}</Button>
      </div>
    )
  }
  if (list.rows.length === 0) return <>{empty}</>
  return (
    <ul className="overflow-hidden rounded-lg border border-border bg-card">{children(list.rows, list.on)}</ul>
  )
}

export function SwitchSection<R, K>(props: SwitchSectionProps<R, K>) {
  const { title, lead, list, count, tokens } = props
  const headingId = `agent-capabilities-${title.toLowerCase()}`
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id={headingId} className="font-serif text-xl font-medium text-foreground">{title}</h2>
        {list.state === 'ready' && <span className="text-xs text-muted-foreground">{count(list.rows.length)}</span>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-xs text-muted-foreground">{lead}</p>
        {list.state === 'ready' && <Estimate tokens={tokens(list.rows, list.on)} assigned={list.on.size} />}
      </div>
      <Body {...props} />
    </section>
  )
}
