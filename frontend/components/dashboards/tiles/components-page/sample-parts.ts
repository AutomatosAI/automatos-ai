/**
 * PRD-300 §5.14 (US-218) — builders for the components page's fixed sample messages and the data model it builds
 * itself: components of core's catalogue, each tile bound to its own feed at `/feeds/<key>`, and the feed states
 * the server would answer, with neutral sample values. Nothing here calls a route. Pure: the clock is given.
 */
import { PAGES_CATALOG_ID, PAGES_PROTOCOL_VERSION } from '@/lib/a2ui/catalog-id'
import { ROOT_ID, type ChartKind, type GoodDirection } from '@/lib/a2ui/limits'
import type { ValueFormat } from '@/lib/dashboards/format'
import type { ToneEntry } from '@/lib/dashboards/status-tones'
import type { DashboardRecord, FeedData, FeedSource, FeedState, FeedStatus, PageComponent, PageMessage } from '@/lib/dashboards/types'

const MINUTE_MS = 60_000
const HOUR_MS = 60 * MINUTE_MS
const DAY_MS = 24 * HOUR_MS
const HOURLY = 3600
const TOOK_MS = 800

export const SHOP: FeedSource = { kind: 'tool', app: 'Shop', name: 'List orders' }
export const PAYMENTS: FeedSource = { kind: 'tool', app: 'Payments', name: 'List payouts' }
export const HELPDESK: FeedSource = { kind: 'tool', app: 'Helpdesk', name: 'List tickets' }
export const BOARD: FeedSource = { kind: 'automatos', read: 'board.stats', name: 'Board' }
export const SPEND: FeedSource = { kind: 'automatos', read: 'spend.summary', name: 'Spend' }

const DESCRIBE = { asks: ['Orders created since the start of this week (Monday, 00:00 UTC).'], shows: 'How many.' }

/** When something happened, `ms` before `now`, as the server writes a time. */
export function before(now: Date, ms: number): string {
  return new Date(now.getTime() - ms).toISOString()
}

export const AGO = { minutes: (n: number) => n * MINUTE_MS, hours: (n: number) => n * HOUR_MS, days: (n: number) => n * DAY_MS }

export interface StateFacts {
  readonly status: FeedStatus
  readonly source: FeedSource
  readonly data: FeedData | null
  readonly fetched?: number | null
  readonly tried?: number | null
  readonly error?: string | null
}

/** A feed's state as the server answers it: times given as how long before `now`. */
export function feedState(now: Date, facts: StateFacts): FeedState {
  const tool = facts.source.kind === 'tool'
  const fetched = facts.fetched === undefined ? AGO.minutes(2) : facts.fetched
  const tried = facts.tried === undefined ? fetched : facts.tried
  return {
    status: facts.status,
    source: facts.source,
    fetched_at: tool && fetched !== null ? before(now, fetched) : null,
    every: tool ? HOURLY : null,
    error: facts.error ?? null,
    data: facts.data,
    took_ms: tool && fetched !== null ? TOOK_MS : null,
    tried_at: tool && tried !== null ? before(now, tried) : null,
    describe: DESCRIBE,
  }
}

/** A binding to `field` of the feed's data. */
export function bound(feed: string, field: string) {
  return { '@path': `/feeds/${feed}/data/${field}` }
}

export interface StatFacts {
  readonly good?: GoodDirection
  readonly changeLabel?: string
  readonly format?: ValueFormat
  readonly withChange?: boolean
}

export function stat(id: string, label: string, feed: string, facts: StatFacts = {}): PageComponent {
  const changeWords = facts.changeLabel === undefined ? {} : { changeLabel: facts.changeLabel }
  const change = facts.withChange === false ? {} : { change: bound(feed, 'change'), ...changeWords }
  const good = facts.good === undefined ? {} : { good: facts.good }
  const format = facts.format === undefined ? {} : { format: facts.format }
  return { id, component: 'Stat', label, value: bound(feed, 'value'), ...change, ...good, ...format, feed }
}

/** A chart: its first series bound to the feed's points; any more are written into the page. */
export function chart(id: string, label: string, kind: ChartKind, feed: string, more: readonly { label: string; points: readonly { x: string; y: number }[] }[] = [], first = 'This week'): PageComponent {
  return { id, component: 'Chart', label, kind, series: [{ label: first, points: bound(feed, 'points') }, ...more], feed }
}

export function table(id: string, label: string, feed: string, columns: readonly Record<string, unknown>[], limit: number): PageComponent {
  return { id, component: 'Table', label, columns, rows: bound(feed, 'rows'), limit, feed }
}

/** A list bound to the feed's rows, showing at most `limit`, with its status colours when given (D22). */
export function list(id: string, label: string, feed: string, limit: number, tones?: readonly ToneEntry[]): PageComponent {
  return { id, component: 'List', label, items: bound(feed, 'rows'), limit, ...(tones === undefined ? {} : { tones }), feed }
}

/** A figure against its target: the figure bound to the feed's value; the target a number or a binding. */
export function progress(id: string, label: string, feed: string, of: number | { '@path': string }, unit?: string): PageComponent {
  return { id, component: 'Progress', label, value: bound(feed, 'value'), of, ...(unit === undefined ? {} : { unit }), feed }
}

export function section(id: string, title: string, children: readonly string[]): PageComponent {
  return { id, component: 'Section', title, children }
}

export function row(id: string, children: readonly string[]): PageComponent {
  return { id, component: 'Columns', children }
}

export function heading(id: string, text: string): PageComponent {
  return { id, component: 'Heading', text }
}

export function paragraph(id: string, text: string): PageComponent {
  return { id, component: 'Text', text }
}

/** One page message: a root Stack over `top`, the parts, and its feeds' states as the data model. */
export function sampleMessage(surfaceId: string, top: readonly string[], parts: readonly PageComponent[], feeds: Readonly<Record<string, FeedState>>): PageMessage {
  return {
    version: PAGES_PROTOCOL_VERSION,
    createSurface: {
      surfaceId,
      catalogId: PAGES_CATALOG_ID,
      components: [{ id: ROOT_ID, component: 'Stack', children: top }, ...parts],
      dataModel: { feeds },
    },
  }
}

/** Points x1… for a chart, from their values. */
export function points(values: readonly number[], prefix = ''): readonly { x: string; y: number }[] {
  return values.map((y, index) => ({ x: `${prefix}${index + 1}`, y }))
}

/** The record "How this is made" names on the components page: a sample dashboard Auto drafted and a person changed. */
export function sampleRecord(now: Date): DashboardRecord {
  return {
    id: 'sample',
    title: 'This week',
    described_as: 'Orders and returns this week, and what sold best.',
    audience: 'workspace',
    made_by_auto: true,
    created_at: before(now, AGO.days(2)),
    updated_at: before(now, AGO.days(1)),
    created_by_name: null,
    updated_by_name: 'A manager',
  }
}
