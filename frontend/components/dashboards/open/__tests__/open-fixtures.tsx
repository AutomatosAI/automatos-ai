/**
 * PRD-300 US-212 — what the open dashboard's tests share: the server's answers, read by Data's parsers, and a
 * stand-in for Tiles' surface that draws one tile's real menu inside the page's `TileProvider` and says whether the
 * page told the tiles they are refreshing. The surface itself is tested by Tiles; here it is the page's wiring.
 */
import { TileProvider, type TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { TileMenu } from '@/components/dashboards/tiles/tile-menu'
import { DASHBOARD_ID, RECORD, SURFACE_ID, TASKS_STATE, changeAnswer, orderState, readAnswer } from '@/lib/dashboards/__tests__/fixtures'
import { parseDashboardAnswer, parseDashboardChange, parseDashboardData } from '@/lib/dashboards/parse'
import type { DashboardAnswer, DashboardChange, DashboardData, DashboardRecord, PageMessage } from '@/lib/dashboards/types'

export const TILE_LABEL = 'Orders since Monday'
export const TILE_ID = 'orders_count'

function parsed<T>(value: T | null): T {
  if (value === null) throw new Error('the fixture is not of its shape')
  return value
}

/** `GET /api/dashboards/{id}`, read; `overrides` are applied to the answer as the server sends it. */
export function readOf(overrides: Record<string, unknown> = {}): DashboardAnswer {
  return parsed(parseDashboardAnswer({ ...readAnswer(), ...overrides }))
}

/** A write's answer with the record changed. */
export function changeOf(record: Partial<DashboardRecord>): DashboardChange {
  return parsed(parseDashboardChange(changeAnswer({ dashboard: { ...RECORD, ...record } })))
}

/** `GET …/data`, read, with the figures fetched at `fetchedAt`. */
export function dataOf(fetchedAt: string): DashboardData {
  const value = { orders: orderState(42, { fetched_at: fetchedAt }), tasks: TASKS_STATE }
  return parsed(
    parseDashboardData({
      messages: [{ version: '1.0', updateDataModel: { surfaceId: SURFACE_ID, path: '/feeds', value } }],
      refreshed_at: fetchedAt,
    }),
  )
}

export const REFRESH_ANSWER = { dashboard: DASHBOARD_ID, feeds: ['orders'], next_tick_seconds: 60 }

/** Tiles' surface, as the page mounts it: one tile with its real menu, inside the page's context. */
export function StandInSurface({ messages, tile }: { messages: readonly PageMessage[]; tile: TileContextValue }) {
  return (
    <TileProvider value={tile}>
      <section aria-label={TILE_LABEL} data-testid="surface" data-messages={messages.length}>
        <p data-testid="surface-refreshing">{tile.refreshing ? 'refreshing' : 'at rest'}</p>
        <TileMenu componentId={TILE_ID} label={TILE_LABEL} />
      </section>
    </TileProvider>
  )
}
