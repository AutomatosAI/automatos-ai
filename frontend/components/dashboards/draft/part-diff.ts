/**
 * PRD-300, the "Tell Auto" bar (A3) — what one sentence did to a dashboard, read by comparing the document before it
 * with the document after it (the comparison that marks "Changed, not saved", `changedIdsOf`), and the marks the tiles
 * are drawn with: changed (accent), new (success), leaving (danger), and the kept changes not saved yet. Containers
 * are never marked: what is counted and drawn is the parts that show something. Pure.
 *
 * `withLeaving` draws the parts a sentence takes out back in their old places, for the screen only, so they can be
 * drawn faded until Keep or Undo. Nothing it returns is saved or sent: the change held is the document after.
 */
import { FEEDS_EXTENSION, ROOT_ID, STACK_CHILDREN } from '@/lib/a2ui/limits'
import { childrenOf, componentsById, feedKeyOf, feedsOf, isContainer, parentOf } from '@/lib/dashboards/document'
import { isRecord } from '@/lib/described-pages/guards'
import type { TileMark } from '@/components/dashboards/tiles/tile-context'
import type { PageComponent, PageMessage } from '@/lib/dashboards/types'

import { changedIdsOf } from './outcomes'

export type { TileMark } from '@/components/dashboards/tiles/tile-context'

export interface PartDiff {
  readonly changed: ReadonlySet<string>
  readonly added: ReadonlySet<string>
  readonly leaving: ReadonlySet<string>
}

const NONE: ReadonlySet<string> = new Set<string>()
export const NO_DIFF: PartDiff = Object.freeze({ changed: NONE, added: NONE, leaving: NONE })
export const NO_MARKS: ReadonlyMap<string, TileMark> = new Map<string, TileMark>()
const COLUMNS = 'Columns'

function drawn(part: PageComponent | undefined): part is PageComponent {
  return part !== undefined && part.id !== ROOT_ID && !isContainer(part)
}

/** What `after` changed, added and took out against `before`; nothing when either is missing. */
export function partDiff(before: PageMessage | null, after: PageMessage | null): PartDiff {
  if (before === null || after === null) return NO_DIFF
  const old = componentsById(before)
  const now = componentsById(after)
  const touched = [...changedIdsOf(before, after)].filter((id) => drawn(now.get(id)))
  return {
    changed: new Set(touched.filter((id) => old.has(id))),
    added: new Set(touched.filter((id) => !old.has(id))),
    leaving: new Set(before.createSurface.components.filter((part) => drawn(part) && !now.has(part.id)).map((part) => part.id)),
  }
}

/** How many parts a diff touches. */
export function diffSize(diff: PartDiff): number {
  return diff.changed.size + diff.added.size + diff.leaving.size
}

function marked(entries: ReadonlyArray<readonly [ReadonlySet<string>, TileMark]>): ReadonlyMap<string, TileMark> {
  return new Map(entries.flatMap(([ids, mark]) => [...ids].map((id) => [id, mark] as const)))
}

/** The marks of the open change: changed, new and leaving. */
export function openMarks(diff: PartDiff): ReadonlyMap<string, TileMark> {
  return marked([[diff.changed, 'changed'], [diff.added, 'new'], [diff.leaving, 'leaving']])
}

/** The marks of the changes kept and not saved: changed, or added. */
export function keptMarks(diff: PartDiff): ReadonlyMap<string, TileMark> {
  return marked([[diff.changed, 'kept'], [diff.added, 'kept_new']])
}

/** The marks of the tiles Auto is working on. */
export function changingMarks(ids: readonly string[]): ReadonlyMap<string, TileMark> {
  return marked([[new Set(ids), 'changing']])
}

/** `first`'s marks over `second`'s. */
export function mergeMarks(first: ReadonlyMap<string, TileMark>, second: ReadonlyMap<string, TileMark>): ReadonlyMap<string, TileMark> {
  return new Map([...second, ...first])
}

interface Placement {
  readonly part: PageComponent
  readonly parentId: string
  readonly index: number
}

/** Where each leaving part goes back: into its old place when that place is still there, is not a row and has room. */
function placementsOf(before: PageMessage, after: PageMessage, leaving: ReadonlySet<string>): readonly Placement[] {
  const now = componentsById(after)
  return before.createSurface.components.flatMap((part) => {
    if (!leaving.has(part.id)) return []
    const parent = parentOf(before, part.id)
    const place = parent === undefined ? undefined : now.get(parent.id)
    if (parent === undefined || place === undefined || place.component === COLUMNS) return []
    return [{ part, parentId: place.id, index: childrenOf(parent).indexOf(part.id) }]
  })
}

function placed(message: PageMessage, placement: Placement): PageMessage {
  const components = message.createSurface.components
  const parent = components.find((part) => part.id === placement.parentId)
  if (parent === undefined || childrenOf(parent).length >= STACK_CHILDREN.max) return message
  const children = childrenOf(parent)
  const at = Math.min(Math.max(placement.index, 0), children.length)
  const next = [...children.slice(0, at), placement.part.id, ...children.slice(at)]
  const parts = components.map((part) => (part.id === parent.id ? { ...part, children: next } : part))
  return { ...message, createSurface: { ...message.createSurface, components: [...parts, placement.part] } }
}

/** The feeds' data a message's data model holds, or none. */
function feedData(message: PageMessage | null): Readonly<Record<string, unknown>> {
  const feeds = message?.createSurface.dataModel?.feeds
  return isRecord(feeds) ? feeds : {}
}

/** `message`'s feeds and data, with what the leaving parts read from `before` (and `figures`, its data) added. */
function withTheirFeeds(message: PageMessage, before: PageMessage, figures: PageMessage | null, parts: readonly PageComponent[]): PageMessage {
  const keys = parts.map(feedKeyOf).filter((key): key is string => key !== null)
  const missing = keys.filter((key) => !(key in feedsOf(message)) && key in feedsOf(before))
  if (missing.length === 0) return message
  const surface = message.createSurface
  const metadata = surface.metadata ?? {}
  const extensions = isRecord(metadata.extensions) ? metadata.extensions : {}
  const feeds = { ...feedsOf(message), ...Object.fromEntries(missing.map((key) => [key, feedsOf(before)[key]])) }
  const oldData = feedData(figures)
  const kept = Object.fromEntries(missing.filter((key) => key in oldData).map((key) => [key, oldData[key]]))
  return {
    ...message,
    createSurface: {
      ...surface,
      metadata: { ...metadata, extensions: { ...extensions, [FEEDS_EXTENSION]: feeds } },
      dataModel: { ...(surface.dataModel ?? {}), feeds: { ...feedData(message), ...kept } },
    },
  }
}

/**
 * `message` (the message drawn for the document after) with the leaving parts back in their places, for the screen.
 * A part whose place went too, or was a row, or is full, is not drawn again. `figures` is a message with the data the
 * leaving parts read (the shown version's), or null.
 */
export function withLeaving(message: PageMessage, before: PageMessage, leaving: ReadonlySet<string>, figures: PageMessage | null): PageMessage {
  if (leaving.size === 0) return message
  const placements = placementsOf(before, message, leaving)
  if (placements.length === 0) return message
  const parts = placements.map((placement) => placement.part)
  return withTheirFeeds(placements.reduce(placed, message), before, figures, parts)
}
