'use client'

/**
 * PRD-315 6.4 — the rows of a list of switches. What the agent has is first; every other row is in one card, closed
 * until it is opened, that says in a line how many it holds. Both show their first rows, then "Show more".
 *
 * A row's place comes from what was last saved, not from its switch: a row that is switched stays where it is, so
 * it does not jump from under the pointer, and it moves with the page's Save.
 */
import type { ReactNode } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import type { FirstRows } from '@/components/shared/fold/show-more'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { TileGrid } from '@/components/shared/page/columns'
import { cn } from '@/lib/utils'
import { othersSummary } from './capabilities-copy'
import { onCount } from './capabilities-model'
import type { ReadyList, SwitchListRead } from './use-switch-list'

/** What the lists read of a row. */
export interface SwitchRowData<K> {
  readonly id: K
  readonly tokens: number
}

/** A row's switch: its state, and whether that state waits for Save. */
export interface SwitchState {
  readonly on: boolean
  readonly unsaved: boolean
}

/** How one list draws its rows. */
export interface RowsLook {
  /** Tiles in a grid (the wide column) instead of one divided list. */
  readonly tiles: boolean
  /** How many rows each part shows first, and how many "Show more" adds. */
  readonly firstOn: number
  readonly firstOthers: number
  /** The line in place of the first part when nothing is on. */
  readonly noneOn: string
  /** The closed card's title and test id. */
  readonly othersTitle: string
  readonly othersTestId: string
}

interface RowsOf<R extends SwitchRowData<K>, K> {
  readonly list: ReadyList<R, K>
  readonly look: RowsLook
  /** Draws one row (with its key). */
  children(row: R, state: SwitchState): ReactNode
}

function stateOf<R, K>({ saved, on }: ReadyList<R, K>, id: K): SwitchState {
  return { on: on.has(id), unsaved: on.has(id) !== saved.has(id) }
}

const LIST_CLASS = 'overflow-hidden rounded-lg border border-border bg-card'
/** Inside a card the list has no frame of its own, and its rows start where the card's title does. */
const INSIDE_CARD_CLASS = '[&>li]:px-0'

interface RowListProps {
  readonly tiles: boolean
  readonly insideCard?: boolean
  readonly shown: Pick<FirstRows<unknown>, 'shown' | 'total' | 'showMore'>
  readonly children: ReactNode
}

function RowList({ tiles, insideCard = false, shown, children }: RowListProps) {
  return (
    <div>
      {tiles
        ? <TileGrid as="ul" tile="small" testId={insideCard ? 'tile-grid-others' : undefined}>{children}</TileGrid>
        : <ul className={cn(insideCard ? INSIDE_CARD_CLASS : LIST_CLASS)}>{children}</ul>}
      <ShowMore list={shown} />
    </div>
  )
}

export interface FoldedRowsProps<R extends SwitchRowData<K>, K> extends RowsOf<R, K> {
  readonly opening: CardOpening
}

/** The rows the agent does not have. */
function othersOf<R extends SwitchRowData<K>, K>(list: ReadyList<R, K>): readonly R[] {
  return list.rows.filter((row) => !list.saved.has(row.id))
}

/** Whether the list has a card to open: some row the agent does not have. */
export function hasOthers<R extends SwitchRowData<K>, K>(list: SwitchListRead<R, K>): boolean {
  return list.state === 'ready' && othersOf(list).length > 0
}

export function FoldedRows<R extends SwitchRowData<K>, K>({ list, look, opening, children }: FoldedRowsProps<R, K>) {
  const others = othersOf(list)
  const waiting = onCount(others, list.on)
  const line = othersSummary(others.length - waiting, waiting)
  const first = useFirstRows(list.rows.filter((row) => list.saved.has(row.id)), look.firstOn)
  const firstOthers = useFirstRows(others, look.firstOthers)
  const draw = (rows: readonly R[]) => rows.map((row) => children(row, stateOf(list, row.id)))
  return (
    <>
      {first.total === 0
        ? <p className="text-sm text-muted-foreground">{look.noneOn}</p>
        : <RowList tiles={look.tiles} shown={first}>{draw(first.shown)}</RowList>}
      {others.length > 0 && (
        <SettingsCard
          title={look.othersTitle} description={line} summary={line} testId={look.othersTestId}
          unsaved={waiting > 0} {...opening}
        >
          <RowList tiles={look.tiles} insideCard shown={firstOthers}>{draw(firstOthers.shown)}</RowList>
        </SettingsCard>
      )}
    </>
  )
}

export interface FilteredRowsProps<R extends SwitchRowData<K>, K> extends RowsOf<R, K> {
  /** Every row the filter matches, on or not. */
  readonly rows: readonly R[]
  readonly noMatch: string
}

/** The filter's matches in one list, whichever part a row was in. */
export function FilteredRows<R extends SwitchRowData<K>, K>({ rows, list, look, noMatch, children }: FilteredRowsProps<R, K>) {
  const first = useFirstRows(rows, look.firstOthers)
  if (rows.length === 0) return <p className="text-sm text-muted-foreground">{noMatch}</p>
  return (
    <RowList tiles={look.tiles} shown={first}>{first.shown.map((row) => children(row, stateOf(list, row.id)))}</RowList>
  )
}
