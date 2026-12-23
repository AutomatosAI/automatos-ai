/**
 * PRD-300 §5.13 (US-215), D24 — what the editor reads from a dashboard's page message, pure:
 * - `partName`: how a part is named on its controls ("Remove “Orders since Monday”"): its label, title or words, else
 *   what it is ("A row");
 * - `moveChoices`: whether Move up and Move down would move a part (into or out of a section too:
 *   lib/dashboards/section-edit.ts), so a move that would be refused is not offered;
 * - `sameDocument`: whether two documents are the same (the editor has changed nothing);
 * - `sharedSource`: the source a tile reads from a connected app, in words, and how many tiles share it;
 * - `figuresFor`: the shown version's figures, when they answer a document changed by hand (it reads no new source).
 * Nothing here changes a message: the edits are Data's (lib/dashboards/edit.ts, section-edit.ts, width-edit.ts).
 */
import { feedKeyOf, feedsOf, isTile, sourceKindOf, tilesOfFeed } from '@/lib/dashboards/document'
import { movePartDown, movePartUp } from '@/lib/dashboards/section-edit'
import { PART_WORDS } from '@/lib/dashboards/labels'
import type { DataMessage, FeedState, PageComponent, PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

import { sourceWhat } from '../tiles/source-line'

const TOOL_SOURCE = 'tool'
/** How much of a heading's or a paragraph's words name it. */
const NAME_CHARACTERS = 60
const ELLIPSIS = '…'

function shortened(text: string): string {
  const characters = [...text]
  return characters.length <= NAME_CHARACTERS ? text : `${characters.slice(0, NAME_CHARACTERS).join('')}${ELLIPSIS}`
}

function wordsOf(component: PageComponent): string | null {
  if (isString(component.label)) return component.label
  if (isString(component.title)) return component.title
  return isString(component.text) ? component.text : null
}

/** A part's name on its controls: its own words, shortened, else what it is. */
export function partName(component: PageComponent): string {
  const words = wordsOf(component)
  if (words !== null && words.trim() !== '') return shortened(words)
  const parts: Readonly<Record<string, string>> = PART_WORDS
  return parts[component.component] ?? component.component
}

/** Whether Move up and Move down would move the part `id`. */
export function moveChoices(message: PageMessage, id: string): { readonly up: boolean; readonly down: boolean } {
  return { up: movePartUp(message, id).refused === null, down: movePartDown(message, id).refused === null }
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
