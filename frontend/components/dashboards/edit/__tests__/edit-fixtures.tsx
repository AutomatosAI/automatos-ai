/**
 * PRD-300 US-215, US-217 — what the editor's and the history's tests share: a stand-in for Tiles' surface that says
 * what the page handed it (the figure, from the `/data` message when one is given, else from the message's own data
 * model; the parts in the root's order; the parts marked changed; the selected one) and two tiles' real menus; the
 * server's answers for the history, read by Data's parsers.
 */
import { TileProvider, type TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { TileMenu } from '@/components/dashboards/tiles/tile-menu'
import { childrenOf, componentOf } from '@/lib/dashboards/document'
import { parseComparison, parseVersionDetail, parseVersions } from '@/lib/dashboards/parse-history'
import type { DashboardComparison, DataMessage, PageMessage, VersionDetail, VersionRow } from '@/lib/dashboards/types'
import { isRecord } from '@/lib/described-pages/guards'

export const TILE_ID = 'orders_count'
export const TILE_LABEL = 'Orders since Monday'
export const TABLE_ID = 'latest'
export const TABLE_LABEL = 'Latest orders'

function parsed<T>(value: T | null): T {
  if (value === null) throw new Error('the fixture is not of its shape')
  return value
}

function totalIn(feeds: unknown): string | null {
  const orders = isRecord(feeds) ? feeds.orders : undefined
  const data = isRecord(orders) ? orders.data : undefined
  return isRecord(data) && typeof data.total === 'number' ? `figure ${data.total}` : null
}

function figureOf(messages: readonly PageMessage[], data: DataMessage | null | undefined): string {
  return totalIn(data?.updateDataModel.value) ?? totalIn(messages[0]?.createSurface.dataModel?.feeds) ?? 'no figure'
}

function orderOf(message: PageMessage | undefined): string {
  const root = message === undefined ? undefined : componentOf(message, 'root')
  return root === undefined ? '' : childrenOf(root).join(' ')
}

/** Tiles' surface, as a page mounts it. */
export function StandInSurface({ messages, data, tile }: { messages: readonly PageMessage[]; data?: DataMessage | null; tile: TileContextValue }) {
  return (
    <TileProvider value={tile}>
      <section aria-label="the dashboard" data-testid="surface">
        <p data-testid="surface-figure">{figureOf(messages, data)}</p>
        <p data-testid="surface-order">{orderOf(messages[0])}</p>
        <p data-testid="surface-parts">{(messages[0]?.createSurface.components ?? []).map((part) => part.id).join(' ')}</p>
        <p data-testid="surface-changed">{[...tile.changedIds].sort().join(' ')}</p>
        <p data-testid="surface-selected">{tile.selectedId ?? 'none'}</p>
        <TileMenu componentId={TILE_ID} label={TILE_LABEL} />
        <TileMenu componentId={TABLE_ID} label={TABLE_LABEL} />
      </section>
    </TileProvider>
  )
}

/** One row of the history as the server sends it. */
export function versionRow(version: string, status: string, overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    version,
    status,
    note: null,
    created_at: '2026-12-08T09:40:00Z',
    by_you: false,
    saved_by_name: 'Ben',
    can_restore: status === 'replaced',
    ...overrides,
  }
}

/** The history, newest first: one that waits, the one shown now, one refused and one shown before. */
export const HISTORY_ANSWER = {
  versions: [
    versionRow('v-4', 'waiting', { note: 'By week, not by day', created_at: '2026-12-10T15:10:00Z' }),
    versionRow('v-3', 'shown', { by_you: true, saved_by_name: 'Ana', note: 'Added the table' }),
    versionRow('v-2', 'refused', { saved_by_name: 'Cy' }),
    versionRow('v-1', 'replaced', { note: 'First version' }),
  ],
}

export function historyOf(answer: unknown = HISTORY_ANSWER): readonly VersionRow[] {
  return parsed(parseVersions(answer))
}

export function versionDetailOf(version: string, status: string, document: PageMessage): VersionDetail {
  return parsed(parseVersionDetail({ ...versionRow(version, status), document }))
}

/** `GET …/compare`, read: `left` beside `right`, with the changes the server found. */
export function comparisonOf(
  left: { version: string; status: string; document: PageMessage },
  right: { version: string; status: string; document: PageMessage },
  changes: readonly Record<string, unknown>[],
): DashboardComparison {
  const side = (one: { version: string; status: string; document: PageMessage }) => ({ ...one, created_at: '2026-12-10T15:10:00Z' })
  return parsed(parseComparison({ left: side(left), right: side(right), changes }))
}
