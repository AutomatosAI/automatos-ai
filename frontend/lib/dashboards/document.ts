/**
 * PRD-300 §5.1 and §5.5 (US-209) — reading a page message: its components by id, each part's parent and children,
 * its feeds (the `app_automatos_feeds` block of `metadata.extensions`), a tile's feed key and the tiles that share a
 * feed. Pure; nothing here changes the message (./edit.ts does, by returning a new one).
 */
import {
  CONTAINER_NAMES,
  FEEDS_EXTENSION,
  FEEDS_ROOT,
  ROOT_ID,
  TILE_COMPONENT_NAMES,
  type TileComponentName,
} from '@/lib/a2ui/limits'
import { type Fields, isRecord, isString } from '@/lib/described-pages/guards'
import type { PageComponent, PageMessage } from './types'

const TOOL_SOURCE = 'tool'

/** A feed's definition as the page declares it: its `source`, its `shape` and, for a tool feed, its `every`. */
export type FeedDefinition = Fields

/** True for a `Stack`, a `Columns` or a `Section`: a part that holds others. */
export function isContainer(component: PageComponent): boolean {
  return CONTAINER_NAMES.some((name) => name === component.component)
}

/** True for a `Stat`, a `Chart`, a `Table`, a `List` or a `Progress`: a part with a source. */
export function isTile(component: PageComponent): component is PageComponent & { readonly component: TileComponentName } {
  return TILE_COMPONENT_NAMES.some((name) => name === component.component)
}

/** The message's components, by id. */
export function componentsById(message: PageMessage): ReadonlyMap<string, PageComponent> {
  return new Map(message.createSurface.components.map((component) => [component.id, component]))
}

/** The part with `id`, or undefined. */
export function componentOf(message: PageMessage, id: string): PageComponent | undefined {
  return message.createSurface.components.find((component) => component.id === id)
}

/** A container's children, in order; none for any other part. */
export function childrenOf(component: PageComponent): readonly string[] {
  const children = component.children
  return Array.isArray(children) ? children.filter(isString) : []
}

/** The container that holds `id`, or undefined for the root and for a part that is not on the page. */
export function parentOf(message: PageMessage, id: string): PageComponent | undefined {
  return message.createSurface.components.find((component) => childrenOf(component).includes(id))
}

/** The page's top part, `root`. */
export function rootOf(message: PageMessage): PageComponent | undefined {
  return componentOf(message, ROOT_ID)
}

/** The ids of `id` and every part under it. */
export function partsUnder(message: PageMessage, id: string): readonly string[] {
  const component = componentOf(message, id)
  if (component === undefined) return []
  return [id, ...childrenOf(component).flatMap((child) => partsUnder(message, child))]
}

/** The page's feeds by key, as declared; none when it declares none. */
export function feedsOf(message: PageMessage): Readonly<Record<string, FeedDefinition>> {
  const extensions = message.createSurface.metadata?.extensions
  const feeds = isRecord(extensions) ? extensions[FEEDS_EXTENSION] : undefined
  if (!isRecord(feeds)) return {}
  return Object.fromEntries(Object.entries(feeds).flatMap(([key, value]) => (isRecord(value) ? [[key, value] as const] : [])))
}

/** The feed key a tile names in its `feed` property, or null. */
export function feedKeyOf(component: PageComponent): string | null {
  return isString(component.feed) ? component.feed : null
}

/** The source kind of a feed definition: `tool`, `automatos` or `module`, or null when it names none. */
export function sourceKindOf(feed: FeedDefinition): string | null {
  return isRecord(feed.source) && isString(feed.source.kind) ? feed.source.kind : null
}

/** True when the page declares a feed read from a connected app: stored and refreshed on a timer. */
export function hasToolFeed(message: PageMessage): boolean {
  return Object.values(feedsOf(message)).some((feed) => sourceKindOf(feed) === TOOL_SOURCE)
}

/** True when the page declares a live telemetry datasource feed (PRD-308). */
export function hasDatasourceFeed(message: PageMessage): boolean {
  return Object.values(feedsOf(message)).some((feed) => sourceKindOf(feed) === 'datasource')
}

/** True when `component` names the feed `key` or binds to a path under it. */
export function usesFeed(component: PageComponent, key: string): boolean {
  if (feedKeyOf(component) === key) return true
  return JSON.stringify(component).includes(`"/${FEEDS_ROOT}/${key}/`)
}

/** The tiles that name the feed `key`: changing its refresh time changes it for all of them. */
export function tilesOfFeed(message: PageMessage, key: string): readonly PageComponent[] {
  return message.createSurface.components.filter((component) => isTile(component) && feedKeyOf(component) === key)
}
