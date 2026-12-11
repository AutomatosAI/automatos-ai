/**
 * PRD-300 §5.13 (US-215) — what the editor reads from a dashboard's page message, pure:
 * - `editorRows`: every part in order under the root, a row's parts under it, each with its name and kind in the
 *   frame's words ("Row 2", "a row of four"; a tile's label and "Stat"), and whether it can move up or down;
 * - `sameDocument`: whether two documents are the same (the editor has changed nothing);
 * - `sharedSource`: the source a tile reads from a connected app, in words, and how many tiles share it;
 * - `figuresFor`: the shown version's figures, when they answer a document changed by hand (it reads no new source).
 * Nothing here changes a message: the edits are Data's (lib/dashboards/edit.ts).
 */
import { ROOT_ID } from '@/lib/a2ui/limits'
import { childrenOf, componentOf, feedKeyOf, feedsOf, isTile, sourceKindOf, tilesOfFeed } from '@/lib/dashboards/document'
import { PART_KIND_WORDS, PART_WORDS, rowName, rowOf } from '@/lib/dashboards/labels'
import type { DataMessage, FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

import { sourceWhat } from '../tiles/source-line'

/** One line of the editor's list. */
export interface EditorRow {
  readonly component: PageComponent
  /** 0 for a part of the dashboard itself, 1 for a part inside a row. */
  readonly depth: number
  readonly name: string
  readonly kind: string
  readonly canMoveUp: boolean
  readonly canMoveDown: boolean
}

const TOOL_SOURCE = 'tool'
const COLUMNS = 'Columns'
/** How much of a heading's or a paragraph's words name it in the list. */
const NAME_CHARACTERS = 60
const ELLIPSIS = '…'

function shortened(text: string): string {
  const characters = [...text]
  return characters.length <= NAME_CHARACTERS ? text : `${characters.slice(0, NAME_CHARACTERS).join('')}${ELLIPSIS}`
}

function kindOf(component: PageComponent): string {
  if (component.component === COLUMNS) return rowOf(childrenOf(component).length)
  const words: Readonly<Record<string, string>> = PART_KIND_WORDS
  return words[component.component] ?? component.component
}

function nameOf(component: PageComponent, rowNumber: number): string {
  if (component.component === COLUMNS) return rowName(rowNumber)
  const words = isString(component.label) ? component.label : isString(component.text) ? component.text : null
  if (words !== null && words !== '') return shortened(words)
  const parts: Readonly<Record<string, string>> = PART_WORDS
  return parts[component.component] ?? component.component
}

function rowOfPart(component: PageComponent, depth: number, index: number, count: number, rowNumber: number): EditorRow {
  return {
    component,
    depth,
    name: nameOf(component, rowNumber),
    kind: kindOf(component),
    canMoveUp: index > 0,
    canMoveDown: index < count - 1,
  }
}

/** The editor's list: the root's parts in order, each row's parts straight under it. */
export function editorRows(message: PageMessage): readonly EditorRow[] {
  const root = componentOf(message, ROOT_ID)
  if (root === undefined) return []
  const top = childrenOf(root).flatMap((id) => {
    const component = componentOf(message, id)
    return component === undefined ? [] : [component]
  })
  return top.flatMap((component, index) => {
    const rows = top.slice(0, index + 1).filter((part) => part.component === COLUMNS).length
    const own = rowOfPart(component, 0, index, top.length, rows)
    const inside = childrenOf(component).flatMap((id, at, all) => {
      const child = componentOf(message, id)
      return child === undefined ? [] : [rowOfPart(child, 1, at, all.length, rows)]
    })
    return [own, ...inside]
  })
}

/** True when the two documents hold the same parts and sources. */
export function sameDocument(left: PageMessage | null, right: PageMessage | null): boolean {
  return JSON.stringify(left) === JSON.stringify(right)
}

/** A tile's source from a connected app: its feed's key, the source in words and how many tiles read it. */
export interface SharedSource {
  readonly key: string
  readonly every: number | null
  readonly what: string | null
  readonly tiles: number
}

/** The source `component` reads, when it is one from a connected app (only those refresh on a timer). */
export function sharedSource(message: PageMessage, component: PageComponent, state: FeedState | undefined): SharedSource | null {
  const key = feedKeyOf(component)
  if (key === null || !isTile(component)) return null
  const feed = feedsOf(message)[key]
  if (feed === undefined || sourceKindOf(feed) !== TOOL_SOURCE) return null
  const every = typeof feed.every === 'number' ? feed.every : null
  return { key, every, what: state === undefined ? null : sourceWhat(state.source), tiles: tilesOfFeed(message, key).length }
}

/** A feed's definition without its `every`: what it reads and how its figures are shaped. */
function readsOf(feed: Readonly<Record<string, unknown>>): string {
  const { every: _every, ...reads } = feed
  return JSON.stringify(reads)
}

/**
 * The shown version's figures for `document`, when they answer it: it is drawn on the same surface and every source
 * it reads is one the shown version reads the same way (a change by hand adds none; how often it refreshes does not
 * change a figure). Undefined when they do not, so the figures are read for it.
 */
export function figuresFor(shown: PageMessage | null, document: PageMessage, figures: DataMessage | null): DataMessage | null | undefined {
  if (shown === null || shown.createSurface.surfaceId !== document.createSurface.surfaceId) return undefined
  const before = feedsOf(shown)
  const answered = Object.entries(feedsOf(document)).every(
    ([key, feed]) => before[key] !== undefined && readsOf(before[key]) === readsOf(feed),
  )
  return answered ? figures : undefined
}
