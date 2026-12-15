/**
 * PRD-300 (owner's decision of 13 Dec 2026) — `dashboard_card@1` parts as the backend writes them (the shared contract:
 * `type`, `title`, `described_as`, `document`), for the chat-card tests. Three cards:
 * - `BOARD_CARD`: a chart of the tasks on the board, a core read (it reads when it comes into view, at any age);
 * - `APP_CARD`: a figure from a made-up shop app, a connected-app read (on view only within a day of the reply);
 * - `LIVE_CARD`: a line of a telemetry query (PRD-308), its first series bound at `series/0/points`, with thresholds:
 *   a datasource read, which follows the connected-app rule.
 * Layout and feed definitions only, never figures; neutral sample names, no real app's action or field.
 */
import { WORKED_FEEDS, CATALOG_ID } from './fixtures'
import { parsePageMessage } from '../parse-page'
import type { DraftAnswer, PageMessage } from '../types'
import type { TurnDashboardCard } from '@/types'

export const CARD_SURFACE = 'dashboard_draft'
export const BOARD_TILE = 'tasks_by_status'
export const APP_TILE = 'orders_since_monday'
/** A figure only the draft route's answer holds: never in a part. */
export const CARD_FIGURE = 7351

/** The board's tasks by status: the worked example's own `tasks` feed, so it can be found on that dashboard. */
export const BOARD_FEED = WORKED_FEEDS.tasks

export const APP_FEED = {
  source: { kind: 'tool', app: 'SHOP', action: 'SHOP_LIST_ORDERS', params: { created_at_min: { time: 'start_of_week' } } },
  shape: { kind: 'count', rows: '/orders' },
  every: 3600,
}

export const LIVE_TILE = 'requests_a_second'

export const LIVE_FEED = {
  source: {
    kind: 'datasource',
    connection_id: '11111111-1111-1111-1111-111111111111',
    engine: 'prometheus',
    query: 'sum(rate(http_requests_total[5m]))',
  },
  shape: { kind: 'series' },
  every: 60,
  thresholds: { warn: 50, critical: 80 },
}

function documentOf(tile: Record<string, unknown>, key: string, feed: unknown): Record<string, unknown> {
  return {
    version: '1.0',
    createSurface: {
      surfaceId: CARD_SURFACE,
      catalogId: CATALOG_ID,
      components: [{ id: 'root', component: 'Stack', children: [tile.id] }, tile],
      metadata: { extensions: { app_automatos_feeds: { [key]: feed } } },
    },
  }
}

export const BOARD_PART = {
  type: 'dashboard_card@1',
  title: 'Tasks by status',
  described_as: 'graph our tasks by status',
  document: documentOf(
    {
      id: BOARD_TILE,
      component: 'Chart',
      label: 'Tasks by status',
      kind: 'bar',
      series: [{ label: 'Tasks by status', points: { '@path': `/feeds/${BOARD_TILE}/data/points` } }],
      feed: BOARD_TILE,
    },
    BOARD_TILE,
    BOARD_FEED,
  ),
}

export const APP_PART = {
  type: 'dashboard_card@1',
  title: 'Orders since Monday',
  described_as: null,
  document: documentOf(
    {
      id: APP_TILE,
      component: 'Stat',
      label: 'Orders since Monday',
      value: { '@path': `/feeds/${APP_TILE}/data/value` },
      format: { style: 'number', digits: 0 },
      feed: APP_TILE,
    },
    APP_TILE,
    APP_FEED,
  ),
}

export const LIVE_PART = {
  type: 'dashboard_card@1',
  title: 'Requests a second',
  described_as: null,
  document: documentOf(
    {
      id: LIVE_TILE,
      component: 'Chart',
      label: 'Requests a second',
      kind: 'line',
      series: [{ label: 'Requests a second', points: { '@path': `/feeds/${LIVE_TILE}/data/series/0/points` } }],
      feed: LIVE_TILE,
    },
    LIVE_TILE,
    LIVE_FEED,
  ),
}

function documentOfPart(part: { document: unknown }): PageMessage {
  const document = parsePageMessage(part.document)
  if (document === null) throw new Error('the fixture is not a page message')
  return document
}

export const BOARD_CARD: TurnDashboardCard = {
  title: BOARD_PART.title,
  describedAs: BOARD_PART.described_as,
  document: documentOfPart(BOARD_PART),
}

export const APP_CARD: TurnDashboardCard = {
  title: APP_PART.title,
  describedAs: null,
  document: documentOfPart(APP_PART),
}

export const LIVE_CARD: TurnDashboardCard = {
  title: LIVE_PART.title,
  describedAs: null,
  document: documentOfPart(LIVE_PART),
}

/** `POST /api/dashboards/draft`'s answer for a card: its document, and the message with the figure. */
export function cardAnswer(card: TurnDashboardCard, figure = CARD_FIGURE): DraftAnswer {
  const state = {
    status: 'ok', source: { kind: 'automatos', read: 'board.stats', name: 'Board' }, fetched_at: null, every: null,
    error: null, data: { value: figure }, took_ms: null, tried_at: null, describe: { asks: [], shows: 'The count.' },
  }
  const keys = Object.keys((card.document.createSurface.metadata?.extensions as Record<string, Record<string, unknown>>).app_automatos_feeds)
  const dataModel = { feeds: Object.fromEntries(keys.map((key) => [key, state])) }
  return { document: card.document, messages: [{ ...card.document, createSurface: { ...card.document.createSurface, dataModel } }], feeds: {} }
}
