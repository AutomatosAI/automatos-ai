/**
 * PRD-300 D24 (editing in place) — what a part's edit frame reads, pure:
 * - `dropPlace`: where a part dragged over another lands, by where the pointer is on it: before or after it (along
 *   the line its neighbours sit on: side by side for a part, one under another for a wide one), or, on a section's
 *   body, into the section;
 * - `dropMove`: the move a drop makes, as Data's `moveTo` (lib/dashboards/width-edit.ts): before or after a part among
 *   its own place's parts (beside the row, for a part of a row the editor kept), or at the end of a section;
 * - `titleEditOf`: what clicking a part's title changes (a tile's label, a section's title, a heading's words);
 * - `bandLines`: how many lines a frame's controls take at its width, so the part under them is never covered;
 * - `takesBarColours`, `barColouringOf`: whether a part has a bar chart's colour chips (bars, one series), and which
 *   is pressed.
 */
import { HEADING_TEXT_MAX, LABEL_MAX, SECTION_TITLE_MAX } from '@/lib/a2ui/limits'
import { childrenOf, componentOf, isTile, parentOf } from '@/lib/dashboards/document'
import { done, refuse, setLabel, setText, type Edited } from '@/lib/dashboards/edit'
import { LABEL_FIELD, NOT_ON_DASHBOARD, TITLE_FIELD, WORDS_FIELD } from '@/lib/dashboards/labels'
import { isSection, setSectionTitle } from '@/lib/dashboards/section-edit'
import type { PageComponent, PageMessage } from '@/lib/dashboards/types'
import { moveTo } from '@/lib/dashboards/width-edit'

import type { Edit } from './use-dashboard-editor'

export type DropPlace = 'before' | 'after' | 'into'
/** The line a drop's mark is drawn along: `x` beside a part, `y` above or under it. */
export type DropAxis = 'x' | 'y'

export interface DropTarget {
  readonly id: string
  readonly place: DropPlace
}

export interface Box {
  readonly left: number
  readonly top: number
  readonly width: number
  readonly height: number
}

export interface Point {
  readonly x: number
  readonly y: number
}

const COLUMNS = 'Columns'
const HEADING = 'Heading'
const CHART = 'Chart'
const BARS = 'bar'
const HALF = 0.5
/** How far into a section's top or bottom edge a drop still lands before or after it, not in it (px). */
export const SECTION_EDGE_PX = 24
/** A part this many times wider than tall has its neighbours above and under it. */
export const WIDE_RATIO = 4

/** Where a part dropped at `point` on the part drawn in `box` lands. */
export function dropPlace(box: Box, point: Point, section: boolean): { readonly place: DropPlace; readonly axis: DropAxis } {
  if (section) {
    if (point.y - box.top < SECTION_EDGE_PX) return { place: 'before', axis: 'y' }
    if (box.top + box.height - point.y < SECTION_EDGE_PX) return { place: 'after', axis: 'y' }
    return { place: 'into', axis: 'y' }
  }
  const axis: DropAxis = box.width > box.height * WIDE_RATIO ? 'y' : 'x'
  const along = axis === 'x' ? (point.x - box.left) / box.width : (point.y - box.top) / box.height
  return { place: along < HALF ? 'before' : 'after', axis }
}

/** The move that drops the part `dragged` at `target`; a drop on itself changes nothing. */
export function dropMove(message: PageMessage, dragged: string, target: DropTarget): Edited {
  if (target.id === dragged) return done(message)
  if (target.place === 'into') {
    const section = componentOf(message, target.id)
    return moveTo(message, dragged, target.id, section === undefined ? 0 : childrenOf(section).length)
  }
  const parent = parentOf(message, target.id)
  if (parent === undefined) return refuse(message, NOT_ON_DASHBOARD)
  if (parent.component === COLUMNS) return dropMove(message, dragged, { id: parent.id, place: target.place })
  const among = childrenOf(parent).filter((child) => child !== dragged)
  const at = among.indexOf(target.id) + (target.place === 'after' ? 1 : 0)
  return moveTo(message, dragged, parent.id, at)
}

/** What clicking a part's title changes: the field's words, its longest length and the edit for the words typed. */
export interface TitleEdit {
  readonly label: string
  readonly max: number
  readonly edit: (words: string) => Edit
}

export function titleEditOf(component: PageComponent): TitleEdit | null {
  const id = component.id
  if (isTile(component)) return { label: LABEL_FIELD, max: LABEL_MAX, edit: (words) => (doc) => setLabel(doc, id, words) }
  if (isSection(component)) {
    return { label: TITLE_FIELD, max: SECTION_TITLE_MAX, edit: (words) => (doc) => setSectionTitle(doc, id, words) }
  }
  if (component.component === HEADING) {
    return { label: WORDS_FIELD, max: HEADING_TEXT_MAX, edit: (words) => (doc) => setText(doc, id, words) }
  }
  return null
}

/** The room a frame's controls take, in px (the 10 px chips of the Command Center's Customize). */
export const FRAME_PADDING_PX = 12
export const LEFT_TOOLS_PX = 112
export const WIDTH_CHIPS_PX = 176
/** The kind chooser (./kind-select.tsx): one select of fixed width, in place of fifteen chips. */
export const KIND_SELECT_PX = 132
export const BAR_COLOUR_CHIPS_PX = 152
export const BAND_GAP_PX = 8
const MIN_ROOM_PX = 96
const MAX_BAND_LINES = 3

/** The two ways a bar chart's bars are coloured, as its chips offer them: one colour, or each bar its own. */
export const BAR_COLOURINGS = ['one', 'each'] as const
export type BarColouring = (typeof BAR_COLOURINGS)[number]

/** True for a chart of bars with one series: the one chart `colourEachBar` colours, so the one with its chips. */
export function takesBarColours(component: PageComponent): boolean {
  const { series } = component
  return component.component === CHART && component.kind === BARS && Array.isArray(series) && series.length === 1
}

/** How a chart's bars are coloured, as written. */
export function barColouringOf(component: PageComponent): BarColouring {
  return component.colourEachBar === true ? 'each' : 'one'
}

/** The chip groups a part's frame draws on its right: its widths (not in a row), a chart's kind chooser, and a bar
 * chart's colours. */
export function chipGroups(component: PageComponent, inRow: boolean): readonly number[] {
  const widths = inRow ? [] : [WIDTH_CHIPS_PX]
  const kinds = component.component === CHART ? [KIND_SELECT_PX] : []
  const colours = takesBarColours(component) ? [BAR_COLOUR_CHIPS_PX] : []
  return [...widths, ...kinds, ...colours]
}

/** How many lines the controls of a frame `width` px wide take (one until it is measured). */
export function bandLines(groups: readonly number[], width: number | null): number {
  if (width === null || groups.length === 0) return 1
  const room = Math.max(width - FRAME_PADDING_PX - LEFT_TOOLS_PX - BAND_GAP_PX, MIN_ROOM_PX)
  const total = groups.reduce((sum, group) => sum + group, 0) + BAND_GAP_PX * (groups.length - 1)
  return Math.min(Math.max(Math.ceil(total / room), 1), MAX_BAND_LINES)
}
