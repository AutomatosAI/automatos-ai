/**
 * PRD-300 §5.14 (US-210) — a tile's source line, always shown: `App · What it asks · when`, in the words of the
 * design's renderer table. "when" is "refreshed 2 min ago" (working, part of the answer), "refreshes hourly"
 * (waiting), "last refreshed 3 days ago" (out of date), "last tried today at 14:02" (failed), "not connected"
 * (which drops what it asks), "not refreshing" (not available here), and "live" for any source read as the page
 * opens (Automatos and a module's records). Pure: the clock is given.
 */
import { EVERY } from '@/lib/a2ui/limits'
import { everyWords, relativeTime, timeAt, type WritingOptions } from '@/lib/dashboards/format'
import {
  AUTOMATOS_SOURCE,
  LIVE,
  NOT_CONNECTED_WORDS,
  NOT_REFRESHING,
  UNCHECKED_SOURCE,
  lastRefreshedLower,
  lastTriedLower,
  refreshedLower,
  refreshesLower,
  sourceLine,
} from '@/lib/dashboards/labels'
import type { FeedSource, FeedState, FeedStatus } from '@/lib/dashboards/types'

/** Who answers a tile's figures, in words: the app's name, "Automatos", the module's name, or that its source no
 * longer passes its check. */
export function sourceName(source: FeedSource): string {
  if (source.kind === 'tool') return source.app
  if (source.kind === 'module') return source.module
  if (source.kind === 'datasource') return source.name
  if (source.kind === 'unchecked') return UNCHECKED_SOURCE
  return AUTOMATOS_SOURCE
}

/** "Shopify · List orders": the source and what it asks, as the sheet's Source line says it. */
export function sourceWhat(source: FeedSource): string {
  if (source.kind === 'unchecked') return UNCHECKED_SOURCE
  if (source.kind === 'datasource') return source.engine ? sourceLine([source.name, source.engine]) : source.name
  return sourceLine([sourceName(source), source.name])
}

type When = (state: FeedState, now: Date, writing: WritingOptions) => string

const willRefresh: When = (state) => refreshesLower(everyWords(state.every ?? EVERY.standard))
const refreshed: When = (state, now, writing) =>
  state.fetched_at === null ? willRefresh(state, now, writing) : refreshedLower(relativeTime(state.fetched_at, now, writing))
const lastRefreshed: When = (state, now, writing) =>
  state.fetched_at === null
    ? willRefresh(state, now, writing)
    : lastRefreshedLower(relativeTime(state.fetched_at, now, writing))
const lastTried: When = (state, now, writing) =>
  state.tried_at === null ? lastRefreshed(state, now, writing) : lastTriedLower(timeAt(state.tried_at, now, writing))

/** A connected app's "when", by the feed's status. */
const TOOL_WHEN: Readonly<Record<FeedStatus, When>> = {
  ok: refreshed,
  partial: refreshed,
  not_yours: refreshed,
  pending: willRefresh,
  stale: lastRefreshed,
  failed: lastTried,
  not_connected: () => NOT_CONNECTED_WORDS,
  unavailable: () => NOT_REFRESHING,
}

/** The tile's source line for its feed's state. */
export function sourceLineOf(state: FeedState, now: Date, writing: WritingOptions = {}): string {
  if (state.source.kind === 'unchecked') return UNCHECKED_SOURCE
  const app = sourceName(state.source)
  if (state.status === 'not_connected') return sourceLine([app, NOT_CONNECTED_WORDS])
  if (state.source.kind === 'datasource') {
    const when = state.status === 'ok' ? LIVE : TOOL_WHEN[state.status](state, now, writing)
    return sourceLine([app, when])
  }
  if (state.source.kind !== 'tool') return sourceLine([app, state.source.name, LIVE])
  return sourceLine([app, state.source.name, TOOL_WHEN[state.status](state, now, writing)])
}
