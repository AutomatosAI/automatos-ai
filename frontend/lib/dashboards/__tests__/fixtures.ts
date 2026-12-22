/**
 * PRD-300 Wave 2 — the server's answers for the dashboards tests, built from the worked example of
 * docs/dashboards/_index.md as it is stored (the `surfaceId` core sets), with neutral sample values.
 *
 * `WORKED_DOCUMENT` is the example as it was written before D23 (a title Heading and a row of Columns): a dashboard
 * stored before parts had a width, which still draws and is what `flattenRows` takes apart. `BY_WIDTH_DOCUMENT` is
 * the example as the docs give it now: no title Heading, no Columns, each part with its width.
 */
import type { DashboardRecord, DataMessage, FeedState, PageComponent, PageMessage } from '../types'

export const CATALOG_ID = 'https://automatos.app/a2ui/catalogs/pages/v1/catalog.json'
export const DASHBOARD_ID = '6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44'
export const SURFACE_ID = 'dashboard_6f1c0d2ab4e84c57a0d39b2f5e7a1c44'
export const WS = 'ws-1'

export const WORKED_COMPONENTS: readonly PageComponent[] = [
  { id: 'root', component: 'Stack', children: ['title', 'intro', 'figures', 'latest'] },
  { id: 'title', component: 'Heading', text: 'Orders and tasks this week' },
  {
    id: 'intro',
    component: 'Text',
    text: "Orders come from the shop's connected app every hour. Tasks are read from the board when the page is opened.",
  },
  { id: 'figures', component: 'Columns', children: ['orders_count', 'tasks_chart'] },
  {
    id: 'orders_count',
    component: 'Stat',
    label: 'Orders since Monday',
    value: { '@path': '/feeds/orders/data/total' },
    format: { style: 'number', digits: 0 },
    feed: 'orders',
  },
  {
    id: 'tasks_chart',
    component: 'Chart',
    label: 'Tasks by status',
    kind: 'bar',
    series: [{ label: 'Tasks', points: { '@path': '/feeds/tasks/data/points' } }],
    feed: 'tasks',
  },
  {
    id: 'latest',
    component: 'Table',
    label: 'Latest orders',
    columns: [
      { key: 'number', label: 'Order' },
      { key: 'total', label: 'Total', format: { style: 'currency', currency: 'EUR', digits: 2 } },
      { key: 'placed', label: 'Placed' },
    ],
    rows: { '@path': '/feeds/orders/data/rows' },
    limit: 10,
    feed: 'orders',
  },
]

export const WORKED_FEEDS = {
  orders: {
    source: { kind: 'tool', app: 'SHOP', action: 'SHOP_LIST_ORDERS', params: { created_at_min: { time: 'start_of_week' } } },
    every: 3600,
    shape: {
      kind: 'table',
      rows: '/orders',
      columns: [
        { key: 'number', field: '/number' },
        { key: 'total', field: '/total_price' },
        { key: 'placed', field: '/created_at' },
      ],
      sort: { by: 'placed', order: 'desc' },
      limit: 10,
    },
  },
  tasks: {
    source: { kind: 'automatos', read: 'board.stats', params: { period: '7d' } },
    shape: { kind: 'series', rows: '/columns', x: { field: '/status' }, y: { agg: 'sum', field: '/count' } },
  },
}

/** The worked example as stored before D23 (a title Heading and a row): layout and feed definitions, no data. */
export const WORKED_DOCUMENT: PageMessage = {
  version: '1.0',
  createSurface: {
    surfaceId: SURFACE_ID,
    catalogId: CATALOG_ID,
    components: WORKED_COMPONENTS,
    metadata: { extensions: { app_automatos_feeds: WORKED_FEEDS } },
  },
}

function partOf(id: string): PageComponent {
  const part = WORKED_COMPONENTS.find((component) => component.id === id)
  if (part === undefined) throw new Error(`the worked example has no part ${id}`)
  return part
}

const LATEST_COLUMNS_BY_WIDTH = [
  { key: 'number', label: 'Order' },
  { key: 'total', label: 'Total', format: { style: 'currency', currency: 'EUR', digits: 2 } },
  { key: 'placed', label: 'Placed', format: { style: 'datetime' } },
]

/** The worked example laid out by width (D23), as docs/dashboards/_index.md gives it now. */
export const BY_WIDTH_DOCUMENT: PageMessage = {
  version: '1.0',
  createSurface: {
    surfaceId: SURFACE_ID,
    catalogId: CATALOG_ID,
    components: [
      { id: 'root', component: 'Stack', children: ['intro', 'orders_count', 'tasks_chart', 'latest'] },
      ...WORKED_COMPONENTS.filter((part) => part.id === 'intro'),
      { ...partOf('orders_count'), width: 'third' },
      { ...partOf('tasks_chart'), width: 'two-thirds' },
      { ...partOf('latest'), width: 'full', columns: LATEST_COLUMNS_BY_WIDTH },
    ],
    metadata: { extensions: { app_automatos_feeds: WORKED_FEEDS } },
  },
}

export const ROWS = [
  { number: '1001', total: 42.5, placed: '2026-12-10T09:00:00Z' },
  { number: '1002', total: 18, placed: '2026-12-10T10:30:00Z' },
]

export function orderState(total: number, overrides: Partial<FeedState> = {}): FeedState {
  return {
    status: 'ok',
    source: { kind: 'tool', app: 'Shop', name: 'List orders' },
    fetched_at: '2026-12-10T21:02:00Z',
    every: 3600,
    error: null,
    data: { rows: ROWS, total },
    took_ms: 800,
    tried_at: '2026-12-10T21:02:00Z',
    describe: { asks: ['Orders created since the start of this week.'], shows: 'The orders, newest first.' },
    ...overrides,
  }
}

export const TASKS_STATE: FeedState = {
  status: 'ok',
  source: { kind: 'automatos', read: 'board.stats', name: 'Board' },
  fetched_at: null,
  every: null,
  error: null,
  data: { points: [{ x: 'done', y: 7 }, { x: 'open', y: 3 }] },
  took_ms: null,
  tried_at: null,
  describe: { asks: ['The last 7 days.'], shows: 'The total of count by status.' },
}

/** The read's message: the stored document with its data model. */
export function readMessage(total: number): PageMessage {
  return {
    version: '1.0',
    createSurface: {
      ...WORKED_DOCUMENT.createSurface,
      dataModel: { feeds: { orders: orderState(total), tasks: TASKS_STATE } },
    },
  }
}

/** `/data`'s message. */
export function dataMessage(total: number): DataMessage {
  return {
    version: '1.0',
    updateDataModel: { surfaceId: SURFACE_ID, path: '/feeds', value: { orders: orderState(total), tasks: TASKS_STATE } },
  }
}

export const RECORD: DashboardRecord = {
  id: DASHBOARD_ID,
  title: 'Orders and tasks this week',
  described_as: 'Orders this week and the tasks on the board.',
  audience: 'workspace',
  made_by_auto: true,
  created_at: '2026-12-10T09:00:00Z',
  updated_at: '2026-12-10T10:00:00Z',
  created_by_name: 'Ana',
  updated_by_name: 'Ben',
}

/** The id of the version the read answers as shown. */
export const SHOWN_VERSION = 'b0c1d2e3-0000-4000-8000-000000000003'

/** `GET /api/dashboards/{id}` as the server sends it. */
export function readAnswer(total = 42): Record<string, unknown> {
  return {
    dashboard: RECORD,
    can_change: true,
    needs_approval: false,
    can_approve: false,
    waiting: null,
    document: WORKED_DOCUMENT,
    shown_version: SHOWN_VERSION,
    catalogue: CATALOG_ID,
    messages: [readMessage(total)],
    refreshed_at: '2026-12-10T21:02:00Z',
  }
}

/** What a write answers: the read without `messages` and `refreshed_at`. */
export function changeAnswer(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  const { messages: _messages, refreshed_at: _refreshed, ...change } = readAnswer()
  return { ...change, ...overrides }
}
