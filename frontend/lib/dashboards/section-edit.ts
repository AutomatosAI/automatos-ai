/**
 * PRD-300 US-232 — a section's edits by hand, pure, of the same form as ./edit.ts' (`(message, …) => {message,
 * refused}`), built on its parts. A section is added at the end of the dashboard with its title and one new paragraph
 * (it holds at least one part); its title changes; a heading, a paragraph or a row is added inside it.
 *
 * A part moves into and out of a section with the controls that move a part today, Move up and Move down:
 * - the first part of a section moved up leaves it, just above it; the last moved down leaves it, just below it;
 * - a part of the dashboard's own list moved up onto a section goes in at its end, moved down onto one, at its start;
 * - anything else moves among its own neighbours, as ./edit.ts' `moveUp` and `moveDown` do.
 * A section, or a part that holds one, never goes inside a section: it moves past it. Removing a section takes
 * everything in it (./edit.ts' `removePart`); `tilesIn` says how many tiles go with it, for the question asked first.
 */
import { SECTION, SECTION_TITLE_MAX } from '@/lib/a2ui/limits'
import { childrenOf, componentOf, isTile, parentOf, partsUnder, rootOf } from './document'
import {
  addUnder,
  changePart,
  childRange,
  done,
  freeIds,
  moveDown,
  moveUp,
  newParts,
  refuse,
  replaced,
  textLength,
  withChildren,
  type Edited,
  type NewPart,
} from './edit'
import {
  NOT_A_SECTION,
  NO_ROOM_AT_TOP,
  ROW_IS_FULL,
  SECTION_FULL,
  SECTION_KEEPS_ONE,
  SECTION_TITLE_LENGTH,
} from './labels'
import type { PageComponent, PageMessage } from './types'

const SECTION_ID = 'section'
const STACK = 'Stack'
const COLUMNS = 'Columns'
/** A title shows something: a letter, a figure, a mark or a symbol (the server's label check). */
const SHOWS_SOMETHING = /[\p{L}\p{N}\p{P}\p{S}]/u
const CONTROL = /\p{Cc}/u

type Side = 'before' | 'after'

/** True for a `Section`. */
export function isSection(component: PageComponent): boolean {
  return component.component === SECTION
}

/** True when the part `id`, or a part under it, is a section. */
export function holdsSection(message: PageMessage, id: string): boolean {
  return partsUnder(message, id).some((part) => {
    const component = componentOf(message, part)
    return component !== undefined && isSection(component)
  })
}

/** How many tiles are in the part `id` (a section, a row), at any depth. */
export function tilesIn(message: PageMessage, id: string): number {
  return partsUnder(message, id).filter((part) => {
    const component = componentOf(message, part)
    return component !== undefined && isTile(component)
  }).length
}

/** The sentence that refuses `title` for a section, or null: 1 to 60 characters that show something. */
export function sectionTitleRefusal(title: string): string | null {
  const length = textLength(title)
  if (length < 1 || length > SECTION_TITLE_MAX) return SECTION_TITLE_LENGTH
  return SHOWS_SOMETHING.test(title) && !CONTROL.test(title) ? null : SECTION_TITLE_LENGTH
}

/** Adds a section titled `title` at the end of the dashboard, holding one new paragraph. */
export function addSection(message: PageMessage, title: string): Edited {
  const refused = sectionTitleRefusal(title)
  if (refused !== null) return refuse(message, refused)
  const [id] = freeIds(message, SECTION_ID, 1)
  const inside = newParts(message, 'text')
  const section: PageComponent = { id, component: SECTION, title, children: [inside[0].id] }
  return addUnder(message, rootOf(message), [section, ...inside], NO_ROOM_AT_TOP)
}

/** A section's title. */
export function setSectionTitle(message: PageMessage, id: string, title: string): Edited {
  return changePart(
    message,
    id,
    (component) => (isSection(component) ? sectionTitleRefusal(title) : NOT_A_SECTION),
    (component) => ({ ...component, title }),
  )
}

/** Adds a heading, a paragraph or a row of new paragraphs at the end of the section `id`. */
export function addToSection(message: PageMessage, id: string, kind: NewPart): Edited {
  const section = componentOf(message, id)
  if (section === undefined || !isSection(section)) return refuse(message, NOT_A_SECTION)
  return addUnder(message, section, newParts(message, kind), SECTION_FULL)
}

/** `id` leaves `section` for the container that holds the section, on `side` of it. */
function moveOut(message: PageMessage, id: string, section: PageComponent, side: Side): Edited {
  const holder = parentOf(message, section.id)
  if (holder === undefined) return side === 'before' ? moveUp(message, id) : moveDown(message, id)
  const left = childrenOf(section).filter((child) => child !== id)
  if (left.length < childRange(section).min) return refuse(message, SECTION_KEEPS_ONE)
  const around = childrenOf(holder)
  if (around.length >= childRange(holder).max) return refuse(message, holder.component === COLUMNS ? ROW_IS_FULL : NO_ROOM_AT_TOP)
  const at = around.indexOf(section.id) + (side === 'before' ? 0 : 1)
  const placed = [...around.slice(0, at), id, ...around.slice(at)]
  return done(replaced(replaced(message, withChildren(section, left)), withChildren(holder, placed)))
}

/** `id` leaves `parent` for `section`, its neighbour: at the section's end when it comes from below, else its start. */
function moveInto(message: PageMessage, id: string, parent: PageComponent, section: PageComponent, side: Side): Edited {
  const inside = childrenOf(section)
  if (inside.length >= childRange(section).max) return refuse(message, SECTION_FULL)
  const placed = side === 'after' ? [...inside, id] : [id, ...inside]
  const left = childrenOf(parent).filter((child) => child !== id)
  return done(replaced(replaced(message, withChildren(parent, left)), withChildren(section, placed)))
}

/** The section beside `id` among `parent`'s parts that `id` may go into, or undefined. */
function sectionBeside(message: PageMessage, id: string, parent: PageComponent, step: number): PageComponent | undefined {
  if (parent.component !== STACK || holdsSection(message, id)) return undefined
  const siblings = childrenOf(parent)
  const beside = siblings[siblings.indexOf(id) + step]
  const component = beside === undefined ? undefined : componentOf(message, beside)
  return component !== undefined && isSection(component) ? component : undefined
}

/** Moves a part one place up: out of the top of its section, into the end of a section above it, or among its neighbours. */
export function movePartUp(message: PageMessage, id: string): Edited {
  const parent = parentOf(message, id)
  if (parent === undefined) return moveUp(message, id)
  if (isSection(parent) && childrenOf(parent)[0] === id) return moveOut(message, id, parent, 'before')
  const above = sectionBeside(message, id, parent, -1)
  return above === undefined ? moveUp(message, id) : moveInto(message, id, parent, above, 'after')
}

/** Moves a part one place down: out of the bottom of its section, into the start of a section below it, or among its neighbours. */
export function movePartDown(message: PageMessage, id: string): Edited {
  const parent = parentOf(message, id)
  if (parent === undefined) return moveDown(message, id)
  const siblings = childrenOf(parent)
  if (isSection(parent) && siblings[siblings.length - 1] === id) return moveOut(message, id, parent, 'after')
  const below = sectionBeside(message, id, parent, 1)
  return below === undefined ? moveDown(message, id) : moveInto(message, id, parent, below, 'before')
}
