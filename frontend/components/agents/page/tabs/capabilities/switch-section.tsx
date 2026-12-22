'use client'

/**
 * PRD-291 §4.3, PRD-315 6.4 — a titled list of switches: how many are on of how many, "Unsaved", the token
 * estimate of what is on, its states, and its rows. What the agent has comes first; the rest is one card, closed
 * until the person opens it (`folded-rows.tsx`). While the list's filter narrows it, every match is shown in one
 * list, wherever the row was, so a filter always searches everything.
 */
import { Coins } from 'lucide-react'
import type { ReactNode } from 'react'

import { Badge } from '@/components/ui/badge'
import { UnsavedChip } from '@/components/shared/fold/chips'
import { LoadFailed, SECTION_HEADING } from '@/components/shared/page/page-parts'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { LOADING, onOf, tokenEstimate } from './capabilities-copy'
import { assignedTokens, onCount } from './capabilities-model'
import { FilteredRows, FoldedRows } from './folded-rows'
import type { FoldedRowsProps, SwitchRowData } from './folded-rows'
import type { ReadyList, SwitchList } from './use-switch-list'

/** PRD-291 §4.9a (D31): the list's filter, a view of the rows that saves nothing. */
export interface SwitchSectionFilter<R, K> {
  /** What is drawn above the rows (the filter's own controls). */
  readonly toolbar: ReactNode
  /** True while it hides something; the count then reads shown of total. */
  readonly active: boolean
  /** The rows it shows, from all of them; `on` is what is on now or was at the last save. */
  rows(rows: readonly R[], on: ReadonlySet<K>): readonly R[]
  /** The count while `active`. */
  count(shown: number, total: number): string
  /** The one line shown when nothing matches. */
  readonly noMatch: string
}

export interface SwitchSectionProps<R extends SwitchRowData<K>, K>
  extends Pick<FoldedRowsProps<R, K>, 'look' | 'opening' | 'children'> {
  readonly title: string
  readonly lead: string
  readonly switches: SwitchList<R, K>
  /** The count's test id: each list on a page has its own. The count is a status, announced as it changes. */
  readonly countTestId: string
  readonly failedText: string
  readonly empty: ReactNode
  readonly filter?: SwitchSectionFilter<R, K>
}

/** The rows the filter shows, or null while there is nothing to narrow. */
function matchesOf<R extends SwitchRowData<K>, K>({ filter, switches }: SwitchSectionProps<R, K>): readonly R[] | null {
  const { list } = switches
  if (!filter?.active || list.state !== 'ready') return null
  return filter.rows(list.rows, new Set([...Array.from(list.saved), ...Array.from(list.on)]))
}

function Estimate({ tokens }: { readonly tokens: number }) {
  if (tokens === 0) return null
  return (
    <Badge variant="secondary" className="shrink-0 text-xs" data-testid="capability-estimate">
      <Coins className="mr-1 h-3 w-3" aria-hidden="true" />
      {tokenEstimate(tokens)}
    </Badge>
  )
}

interface RowsProps<R extends SwitchRowData<K>, K> {
  readonly section: SwitchSectionProps<R, K>
  readonly list: ReadyList<R, K>
  readonly matches: readonly R[] | null
}

function Rows<R extends SwitchRowData<K>, K>({ section, list, matches }: RowsProps<R, K>) {
  const { filter, look, opening, children } = section
  return (
    <>
      {filter?.toolbar}
      {filter && matches
        ? <FilteredRows rows={matches} list={list} look={look} noMatch={filter.noMatch}>{children}</FilteredRows>
        : <FoldedRows list={list} look={look} opening={opening}>{children}</FoldedRows>}
    </>
  )
}

export function SwitchSection<R extends SwitchRowData<K>, K>(props: SwitchSectionProps<R, K>) {
  const { title, lead, switches, countTestId, failedText, empty, filter } = props
  const { list } = switches
  const headingId = `agent-capabilities-${title.toLowerCase()}`
  const ready = list.state === 'ready' && list.rows.length > 0 ? list : null
  const matches = matchesOf(props)
  const countOf = (shown: ReadyList<R, K>) => (
    filter && matches ? filter.count(matches.length, shown.rows.length) : onOf(onCount(shown.rows, shown.on), shown.rows.length)
  )
  return (
    <section aria-labelledby={headingId} className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 id={headingId} className={SECTION_HEADING}>{title}</h2>
          {switches.dirty && <UnsavedChip />}
        </div>
        {ready && <span role="status" className="text-xs text-muted-foreground" data-testid={countTestId}>{countOf(ready)}</span>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{lead}</p>
        {ready && <Estimate tokens={assignedTokens(ready.rows, ready.on)} />}
      </div>
      {list.state === 'loading' && <p role="status" className="text-sm text-muted-foreground">{LOADING}</p>}
      {list.state === 'failed' && <LoadFailed message={failedText} onRetry={switches.retry} />}
      {list.state === 'ready' && ready === null && empty}
      {ready && <Rows section={props} list={ready} matches={matches} />}
    </section>
  )
}
