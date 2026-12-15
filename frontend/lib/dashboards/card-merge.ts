/**
 * PRD-300 (owner's decision of 13 Dec 2026) — a dashboard tile from the chat added to a dashboard, as a pure edit of the
 * form of ./edit.ts: it returns a NEW message and never touches the ones given, and where it cannot add the tile it
 * answers the dashboard as it was and the sentence that says why. The result is held as an unsaved change, never saved.
 *
 * - The tile's feed: a feed already on the dashboard with the same definition (its source, its shape and a telemetry
 *   feed's `thresholds`, where `null`, none and levels all null are the same, as is a null level and one left out; how
 *   often it refreshes does not count) is read by the new tile too, and the card's own is left out. Otherwise the card's feed is
 *   added under its own key, or a free one (`<key>_<n>`, cut to 32 characters) when that key is taken, and the tile's
 *   `feed` and every binding under `/feeds/<key>/` follow it. A dashboard reads at most 12 feeds.
 * - The tile's id: its own, or a free one of the same form when that id is taken.
 * - Its width, when it has none: a third for a figure (Stat, Progress), a half for a chart, a table or a list.
 * - Its place: at the end of the dashboard (`addUnder`, which keeps the caps of 40 parts and 20 at the top).
 *
 * `cardAsNewDraft` is the card as a new dashboard's draft, as the chat's draft card hands one over.
 */
import { FEEDS_MAX, FEEDS_ROOT, NAME_MAX, type PartWidth } from '@/lib/a2ui/limits'
import { isRecord } from '@/lib/described-pages/guards'
import type { TurnDashboardCard } from '@/types'

import { childrenOf, componentOf, feedKeyOf, feedsOf, isTile, rootOf, type FeedDefinition } from './document'
import { addUnder, done, refuse, withFeeds, type Edited } from './edit'
import { NO_ROOM_AT_TOP } from './labels'
import { NOT_A_CARD, TOO_MANY_FEEDS } from './labels-chat-card'
import type { DashboardDraft, PageComponent, PageMessage } from './types'

/** The width a tile gets on a dashboard when the card gave it none. */
const DEFAULT_WIDTHS: Readonly<Record<string, PartWidth>> = Object.freeze({
  Stat: 'third',
  Progress: 'third',
  Chart: 'half',
  Table: 'half',
  List: 'half',
})
const PATH_KEY = '@path'
const NAME_JOIN = '_'

/** `value` with every object's keys in order, so two definitions compare by what they say. */
function sortedKeys(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortedKeys)
  if (!isRecord(value)) return value
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortedKeys(value[key])]))
}

/**
 * A feed's thresholds as they count when two feeds are compared: each level that holds a value, or undefined when none
 * does. A level that is null is the same as one left out, and `null`, none and an object of null levels are all no
 * thresholds. The server's `_checked_thresholds` (orchestrator/services/dashboards/feeds/definition.py) stores none
 * only for a missing key or null, refuses `{}` and levels all null (BAD_THRESHOLDS), and drops a null level beside a
 * set one; here they only need to compare as the same feed. A level of 0 is a real threshold.
 */
function thresholdsSaid(thresholds: unknown): unknown {
  if (!isRecord(thresholds)) return thresholds ?? undefined
  const levels = Object.entries(thresholds).filter(([, level]) => level !== null && level !== undefined)
  return levels.length === 0 ? undefined : Object.fromEntries(levels)
}

/**
 * True when two feeds read the same source in the same shape with the same thresholds (blank thresholds on both are
 * the same: `thresholdsSaid`); how often each refreshes does not count. Two thresholds of different numbers are two
 * Warn and Critical lines, so two feeds.
 */
export function sameFeed(one: FeedDefinition, other: FeedDefinition): boolean {
  const said = (feed: FeedDefinition) =>
    JSON.stringify(sortedKeys({ source: feed.source, shape: feed.shape, thresholds: thresholdsSaid(feed.thresholds) }))
  return said(one) === said(other)
}

/** `base` when no name in `taken` has it, else the first free `<base>_<n>`, cut to 32 characters. */
export function freeName(taken: ReadonlySet<string>, base: string): string {
  if (!taken.has(base)) return base
  const tries = Array.from({ length: taken.size + 1 }, (_, index) => {
    const suffix = `${NAME_JOIN}${index + 1}`
    return `${base.slice(0, NAME_MAX - suffix.length)}${suffix}`
  })
  return tries.find((name) => !taken.has(name)) ?? base
}

/** A binding's path under `/feeds/<from>/` moved under `/feeds/<to>/`; any other path as it was. */
function movedPath(path: string, from: string, to: string): string {
  const old = `/${FEEDS_ROOT}/${from}`
  return path === old || path.startsWith(`${old}/`) ? `/${FEEDS_ROOT}/${to}${path.slice(old.length)}` : path
}

/** `value` with every binding to the feed `from` bound to `to` instead. */
function rebound(value: unknown, from: string, to: string): unknown {
  if (Array.isArray(value)) return value.map((item) => rebound(item, from, to))
  if (!isRecord(value)) return value
  return Object.fromEntries(
    Object.entries(value).map(([key, item]) => [
      key,
      key === PATH_KEY && typeof item === 'string' ? movedPath(item, from, to) : rebound(item, from, to),
    ]),
  )
}

/** The card's one tile, and its feed's key and definition; undefined when the card holds none. */
function tileOf(card: PageMessage): { tile: PageComponent; key: string; feed: FeedDefinition } | undefined {
  const root = rootOf(card)
  const tile = root === undefined ? undefined : componentOf(card, childrenOf(root)[0] ?? '')
  const key = tile === undefined ? null : feedKeyOf(tile)
  const feed = key === null ? undefined : feedsOf(card)[key]
  if (tile === undefined || !isTile(tile) || key === null || feed === undefined) return undefined
  return { tile, key, feed }
}

/** The tile as it joins the dashboard: its id, its feed's key and bindings, and a width when it had none. */
function placedTile(tile: PageComponent, id: string, from: string, to: string): PageComponent {
  const bound = rebound(tile, from, to) as PageComponent
  const width = tile.width === undefined ? DEFAULT_WIDTHS[tile.component] : undefined
  return { ...bound, id, feed: to, ...(width === undefined ? {} : { width }) }
}

/** Adds the card's tile, and its feed when the dashboard has none like it, at the end of `base`. */
export function addCardTo(base: PageMessage, card: PageMessage): Edited {
  const found = tileOf(card)
  if (found === undefined) return refuse(base, NOT_A_CARD)
  const feeds = feedsOf(base)
  const same = Object.keys(feeds).find((key) => sameFeed(feeds[key], found.feed))
  if (same === undefined && Object.keys(feeds).length >= FEEDS_MAX) return refuse(base, TOO_MANY_FEEDS)
  const key = same ?? freeName(new Set(Object.keys(feeds)), found.key)
  const id = freeName(new Set(base.createSurface.components.map((component) => component.id)), found.tile.id)
  const added = addUnder(base, rootOf(base), [placedTile(found.tile, id, found.key, key)], NO_ROOM_AT_TOP)
  if (added.refused !== null || same !== undefined) return added
  return done(withFeeds(added.message, { ...feeds, [key]: found.feed }))
}

/** The card as a new dashboard's draft: its title, the person's sentence and its document. */
export function cardAsNewDraft(card: TurnDashboardCard): DashboardDraft {
  return { title: card.title, described_as: card.describedAs, document: card.document, dashboard_id: null }
}
