/**
 * PRD-300 §5.13 (US-215) — what the editor reads from a dashboard's page message, pure:
 * - `editorRows`: every part in order under the root, a row's or a section's parts under it, each with its name and
 *   kind in the frame's words ("Row 2", "a row of four"; a tile's label and "Stat"; a section's title and
 *   "Section"), the section it sits in (folding the section hides it), and whether Move up and Move down would move
 *   it (into or out of a section too: lib/dashboards/section-edit.ts);
 * - `sameDocument`: whether two documents are the same (the editor has changed nothing);
 * - `sharedSource`: the source a tile reads from a connected app, in words, and how many tiles share it;
 * - `figuresFor`: the shown version's figures, when they answer a document changed by hand (it reads no new source).
 * Nothing here changes a message: the edits are Data's (lib/dashboards/edit.ts).
 */
import { ROOT_ID } from '@/lib/a2ui/limits'
import { childrenOf, componentOf, feedKeyOf, feedsOf, isTile, sourceKindOf, tilesOfFeed } from '@/lib/dashboards/document'
import { isSection, movePartDown, movePartUp } from '@/lib/dashboards/section-edit'
import { PART_KIND_WORDS, PART_WORDS, rowName, rowOf } from '@/lib/dashboards/labels'
import type { DataMessage, FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

import { sourceWhat } from '../tiles/source-line'

/** One line of the editor's list. */
export interface EditorRow {
  readonly component: PageComponent
  /** 0 for a part of the dashboard itself, 1 for a part inside a row or a section, 2 inside a row in a section. */
  readonly depth: number
  /** The section the part sits in, at any depth, or null. */
  readonly section: string | null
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

function wordsOf(component: PageComponent): string | null {
  if (isString(component.label)) return component.label
  if (isString(component.title)) return component.title
  return isString(component.text) ? component.text : null
}

function nameOf(component: PageComponent, rowNumber: number): string {
  if (component.component === COLUMNS) return rowName(rowNumber)
  const words = wordsOf(component)
  if (words !== null && words !== '') return shortened(words)
  const parts: Readonly<Record<string, string>> = PART_WORDS
  return parts[component.component] ?? component.component
}

interface Placed {
  readonly component: PageComponent
  readonly depth: number
  readonly section: string | null
}

/** `id` and every part under it, depth first, each with its depth and the section it sits in. */
function placedUnder(message: PageMessage, id: string, depth: number, section: string | null): readonly Placed[] {
  const component = componentOf(message, id)
  if (component === undefined) return []
  const inner = isSection(component) ? id : section
  return [{ component, depth, section }, ...childrenOf(component).flatMap((child) => placedUnder(message, child, depth + 1, inner))]
}

/** The editor's list: the root's parts in order, each row's and each section's parts straight under it. */
export function editorRows(message: PageMessage): readonly EditorRow[] {
  const root = componentOf(message, ROOT_ID)
  if (root === undefined) return []
  const placed = childrenOf(root).flatMap((id) => placedUnder(message, id, 0, null))
  return placed.map(({ component, depth, section }, index) => {
    const rows = placed.slice(0, index + 1).filter((part) => part.component.component === COLUMNS).length
    return {
      component,
      depth,
      section,
      name: nameOf(component, rows),
      kind: kindOf(component),
      canMoveUp: movePartUp(message, component.id).refused === null,
      canMoveDown: movePartDown(message, component.id).refused === null,
    }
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
