'use client'

/** PRD-291 §4.3 — a titled list of switches: its count, its lead, the popup's token estimate, and its states. */
import { Coins } from 'lucide-react'
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { LoadFailed, SECTION_HEADING } from '../../tab-parts'
import { READABLE_CLASS, TileGrid } from '../../tab-layout'
import { LOADING, assignedCount, tokenEstimate } from './capabilities-copy'
import type { SwitchListRead } from './use-switch-list'

/** PRD-291 §4.9a (D31): a view of the rows (a filter), shown as tiles in a grid. */
export interface SwitchSectionView<R, K> {
  /** The rows to show, from all of them and the ones that are on. */
  rows(rows: readonly R[], on: ReadonlySet<K>): readonly R[]
  /** True while the view hides something; the count then reads shown of total. */
  readonly active: boolean
  /** The count while `active`. */
  count(shown: number, total: number): string
  /** What is drawn above the rows (the filter). */
  readonly toolbar: ReactNode
  /** The one line shown when nothing matches. */
  readonly noMatch: string
}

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
  /** Optional: a filter and a tile grid, as the Skills list has. Without it, one divided list. */
  readonly view?: SwitchSectionView<R, K>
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

function ViewBody<R, K>({ view, rows, on, children }: {
  view: SwitchSectionView<R, K>; rows: readonly R[]; on: ReadonlySet<K>; children: SwitchSectionProps<R, K>['children']
}) {
  const shown = view.rows(rows, on)
  if (shown.length === 0) return <p className="text-sm text-muted-foreground" data-testid="no-match">{view.noMatch}</p>
  return <TileGrid as="ul" tile="medium">{children(shown, on)}</TileGrid>
}

function Body<R, K>({ list, failedText, empty, onRetry, view, children }: SwitchSectionProps<R, K>) {
  if (list.state === 'loading') return <p role="status" className="text-sm text-muted-foreground">{LOADING}</p>
  if (list.state === 'failed') {
    return <LoadFailed message={failedText} onRetry={onRetry} />
  }
  if (list.rows.length === 0) return <>{empty}</>
  return (
    <>
      {view?.toolbar}
      {view ? (
        <ViewBody view={view} rows={list.rows} on={list.on}>{children}</ViewBody>
      ) : (
        <ul className="overflow-hidden rounded-lg border border-border bg-card">{children(list.rows, list.on)}</ul>
      )}
    </>
  )
}

function countOf<R, K>({ list, count, view }: SwitchSectionProps<R, K>): string | null {
  if (list.state !== 'ready') return null
  if (!view?.active) return count(list.rows.length)
  return view.count(view.rows(list.rows, list.on).length, list.rows.length)
}

export function SwitchSection<R, K>(props: SwitchSectionProps<R, K>) {
  const { title, lead, list, tokens } = props
  const headingId = `agent-capabilities-${title.toLowerCase()}`
  const count = countOf(props)
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 id={headingId} className={SECTION_HEADING}>{title}</h2>
        {count !== null && <span className="text-xs text-muted-foreground" data-testid="capability-count">{count}</span>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{lead}</p>
        {list.state === 'ready' && <Estimate tokens={tokens(list.rows, list.on)} assigned={list.on.size} />}
      </div>
      <Body {...props} />
    </section>
  )
}
