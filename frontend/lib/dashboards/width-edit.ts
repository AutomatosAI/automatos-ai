/**
 * PRD-300 D23 and D24 (editing in place, the owner's answers of 11 Dec 2026) — the pure edits a dashboard edited in
 * place is built on, of the same form as ./edit.ts' (`(message, …) => {message, refused}`): each returns a NEW message
 * and never touches the one given, keeps every rule ./edit.ts keeps (ids, the caps, one parent for each part), and
 * where it cannot, answers the message given and the sentence that says why.
 *
 * - `setWidth`: a part's width, one of five. `full` is written by leaving the width out, as a part without one is full,
 *   so setting a part back to full changes nothing a comparison would name.
 * - `moveTo`: a part to a place (the dashboard itself or a section) at a position, counted from 0 among the place's
 *   parts once the part is taken out of where it was; a position past the end puts it last. Never into a row (a
 *   `Columns`), never a section into a section, and never so a row keeps fewer than two parts, a section none, or a
 *   place holds more than twenty.
 * - `flattenRows`: an older dashboard laid out in rows, laid out by width. Each `Columns` directly under the root or a
 *   section is replaced, where it stood, by its parts, each given the width the row gave it (two a half, three a third,
 *   four a quarter) unless it already had one, and the row itself is removed. A row inside a row is taken apart in
 *   turn. A row whose parts would put more than twenty parts in one place stays as it is: then the answer holds every
 *   row that could be taken apart, and `refused` says that some stayed. The server never converts a stored version;
 *   the editor calls this when editing starts.
 *
 * A chart's kind and a tile's label have their edits already (./chart-edit.ts `setChartKind`, ./edit.ts `setLabel`).
 */
import {
  COMPONENTS_MAX,
  DASHBOARD_COMPONENT_NAMES,
  FULL_WIDTH,
  PART_WIDTHS,
  ROOT_ID,
  type PartWidth,
} from '@/lib/a2ui/limits'
import { childrenOf, componentOf, parentOf } from './document'
import {
  DASHBOARD_PART_WORDS,
  changePart,
  childRange,
  done,
  keepsWords,
  refuse,
  replaced,
  withChildren,
  withComponents,
  type Edited,
} from './edit'
import {
  CANNOT_MOVE_ROOT,
  NOT_ON_DASHBOARD,
  NOT_A_PLACE,
  NOT_A_POSITION,
  NOT_A_WIDTH,
  NOT_INTO_A_ROW,
  NO_ROOM_AT_TOP,
  NO_WIDTH,
  ROWS_KEPT,
  SECTION_FULL,
  SECTION_IN_SECTION,
} from './labels'
import { holdsSection, isSection } from './section-edit'
import type { PageComponent, PageMessage } from './types'

const STACK = 'Stack'
const COLUMNS = 'Columns'
/** The width each part of a row of two, three or four takes when the row is taken apart. */
const ROW_WIDTHS: Readonly<Record<number, PartWidth>> = { 2: 'half', 3: 'third', 4: 'quarter' }
/** The components that take a width: every one a dashboard may hold but a `Stack` (catalogue.py WIDTH_PROP). */
const TAKES_A_WIDTH: ReadonlySet<string> = new Set<string>(DASHBOARD_COMPONENT_NAMES.filter((name) => name !== STACK))

/** True for one of the five widths. */
export function isPartWidth(width: unknown): width is PartWidth {
  return PART_WIDTHS.some((name) => name === width)
}

/** A part's width as written, or `full` when it has none. */
export function widthOf(component: PageComponent): PartWidth {
  return isPartWidth(component.width) ? component.width : FULL_WIDTH
}

/** A copy of `component` with `width`: written out, or left out for `full`. */
function withWidth(component: PageComponent, width: PartWidth): PageComponent {
  const { width: _width, ...rest } = component
  return width === FULL_WIDTH ? rest : { ...rest, width }
}

/** A part's width: a quarter, a third, a half, two-thirds or full. */
export function setWidth(message: PageMessage, id: string, width: PartWidth): Edited {
  if (!isPartWidth(width)) return refuse(message, NOT_A_WIDTH)
  return changePart(
    message,
    id,
    (component) => (TAKES_A_WIDTH.has(component.component) ? null : NO_WIDTH),
    (component) => withWidth(component, width),
  )
}

/** The sentence that refuses moving `id` from `from` into `to` at `index`, or null. */
function placeRefusal(message: PageMessage, id: string, from: PageComponent, to: PageComponent, index: number): string | null {
  if (!Number.isInteger(index) || index < 0) return NOT_A_POSITION
  if (to.component === COLUMNS) return NOT_INTO_A_ROW
  if (to.id !== ROOT_ID && !isSection(to)) return NOT_A_PLACE
  if (isSection(to) && holdsSection(message, id)) return SECTION_IN_SECTION
  if (from.id === to.id) return null
  if (childrenOf(from).length - 1 < childRange(from).min) return keepsWords(from, DASHBOARD_PART_WORDS)
  if (childrenOf(to).length >= childRange(to).max) return isSection(to) ? SECTION_FULL : NO_ROOM_AT_TOP
  return null
}

/** `message` with `id` taken out of `from` and put in `to` at `index` (at the end when past it). */
function placed(message: PageMessage, id: string, from: PageComponent, to: PageComponent, index: number): PageMessage {
  const left = childrenOf(from).filter((child) => child !== id)
  const among = from.id === to.id ? left : childrenOf(to)
  const at = Math.min(index, among.length)
  const order = [...among.slice(0, at), id, ...among.slice(at)]
  const taken = from.id === to.id ? message : replaced(message, withChildren(from, left))
  return replaced(taken, withChildren(to, order))
}

/** Moves a part to the dashboard itself or a section (`parentId`), at `index` among its parts. */
export function moveTo(message: PageMessage, id: string, parentId: string, index: number): Edited {
  if (id === ROOT_ID) return refuse(message, CANNOT_MOVE_ROOT)
  const from = parentOf(message, id)
  const to = componentOf(message, parentId)
  if (from === undefined || to === undefined) return refuse(message, NOT_ON_DASHBOARD)
  const refused = placeRefusal(message, id, from, to, index)
  return refused === null ? done(placed(message, id, from, to, index)) : refuse(message, refused)
}

/** One place's parts with each row in it replaced by the row's parts where they fit; the rows taken apart; and
 * whether a row had to stay. */
interface Flattened {
  readonly children: readonly string[]
  readonly rows: readonly PageComponent[]
  readonly kept: boolean
}

function rowAt(message: PageMessage, id: string): PageComponent | undefined {
  const component = componentOf(message, id)
  return component !== undefined && component.component === COLUMNS ? component : undefined
}

function flattenIn(message: PageMessage, place: PageComponent): Flattened {
  const ids = childrenOf(place)
  const max = childRange(place).max
  const start: Flattened = { children: [], rows: [], kept: false }
  return ids.reduce<Flattened>((sofar, id, at) => {
    const row = rowAt(message, id)
    if (row === undefined) return { ...sofar, children: [...sofar.children, id] }
    const parts = childrenOf(row)
    if (sofar.children.length + parts.length + (ids.length - at - 1) > max) {
      return { ...sofar, children: [...sofar.children, id], kept: true }
    }
    return { children: [...sofar.children, ...parts], rows: [...sofar.rows, row], kept: sofar.kept }
  }, start)
}

/** The width each part of the rows taken apart takes, by how many the row held. */
function rowWidths(rows: readonly PageComponent[]): ReadonlyMap<string, PartWidth> {
  return new Map(
    rows.flatMap((row) => {
      const width = ROW_WIDTHS[childrenOf(row).length]
      return width === undefined ? [] : childrenOf(row).map((part) => [part, width] as const)
    }),
  )
}

/** A part with its new children (a place) and its row's width (a part of a row), keeping a width it had. A `Stack` takes
 * no width, so one in a row is left as it is. */
function rewritten(component: PageComponent, children: readonly string[] | undefined, width: PartWidth | undefined): PageComponent {
  const placedIn = children === undefined ? component : withChildren(component, children)
  return width === undefined || isPartWidth(placedIn.width) || !TAKES_A_WIDTH.has(placedIn.component) ? placedIn : { ...placedIn, width }
}

/** One pass: every row directly under the root or a section taken apart where it fits. */
function flattenOnce(message: PageMessage): { readonly message: PageMessage; readonly flattened: boolean; readonly kept: boolean } {
  const places = message.createSurface.components.filter((component) => component.id === ROOT_ID || isSection(component))
  const results = places.map((place) => ({ id: place.id, ...flattenIn(message, place) }))
  const rows = results.flatMap((result) => result.rows)
  const kept = results.some((result) => result.kept)
  if (rows.length === 0) return { message, flattened: false, kept }
  const gone = new Set(rows.map((row) => row.id))
  const widths = rowWidths(rows)
  const childrenFor = new Map(results.map((result) => [result.id, result.children] as const))
  const components = message.createSurface.components
    .filter((component) => !gone.has(component.id))
    .map((component) => rewritten(component, childrenFor.get(component.id), widths.get(component.id)))
  return { message: withComponents(message, components), flattened: true, kept }
}

function flattenFrom(message: PageMessage, passes: number): Edited {
  const pass = flattenOnce(message)
  if (pass.flattened && passes > 1) return flattenFrom(pass.message, passes - 1)
  return pass.kept ? { message: pass.message, refused: ROWS_KEPT } : done(pass.message)
}

/** An older dashboard's rows laid out by width (module docstring). */
export function flattenRows(message: PageMessage): Edited {
  return flattenFrom(message, COMPONENTS_MAX)
}
