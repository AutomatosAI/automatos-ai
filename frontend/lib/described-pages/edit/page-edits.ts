/**
 * PRD-288 Wave 3 (§11.4) on PRD-300's message (US-221): the edits a manager makes to one part of a module's page:
 * a list's columns, filters and sort, a Tiles' tiles, a heading's or a paragraph's words. Each is in the form of the
 * dashboards' edits (lib/dashboards/edit.ts): `(message, …) => {message, refused}`, a NEW message and never the one
 * given changed; an edit that would pass a cap answers the message it was given and the sentence that says why (the
 * editor also disables those controls with the `can…` functions).
 *
 * A heading's or a paragraph's words are the dashboards' `setText`. The one difference a module's editor has kept
 * since Wave 3 is that a person may empty a heading, a paragraph or a tile label while typing: the empty text is
 * held, and the editor will not save until it is filled (`hasEmptyText`). The order of the parts, removing and
 * adding are in ./page-tree.ts.
 */
import { componentOf } from '@/lib/dashboards/document'
import { setText, type Edited } from '@/lib/dashboards/edit'
import { NOT_WORDS } from '@/lib/dashboards/labels'
import type { PageComponent as MessagePart, PageMessage } from '@/lib/dashboards/types'

import { recordPartOf } from '../record-parts'
import type { ComponentOf, PageComponent, SortBy, TileSpec } from '../types'
import { MAX_LIST_COLUMNS, MAX_LIST_FILTERS, MAX_TILES, MIN_LIST_COLUMNS, MIN_TILES } from './caps'
import { COLUMNS_RANGE, FILTERS_RANGE, NOT_A_LIST, NOT_ON_PAGE, NOT_TILES, NO_SUCH_TILE, TILES_RANGE } from './labels'

type ListPart = ComponentOf<'RecordList'>
type TilesPart = ComponentOf<'Tiles'>

const NOTHING = ''

function done(message: PageMessage): Edited {
  return { message, refused: null }
}

function refuse(message: PageMessage, sentence: string): Edited {
  return { message, refused: sentence }
}

/** `message` with the part `next` in the place of the part with its id. */
function replaced(message: PageMessage, next: MessagePart): PageMessage {
  const components = message.createSurface.components.map((part) => (part.id === next.id ? next : part))
  return { ...message, createSurface: { ...message.createSurface, components } }
}

/** The record part `id` of the kind `matches` allows, or the sentence that says why it is not one. */
function partOf<T extends PageComponent>(
  message: PageMessage,
  id: string,
  matches: (part: PageComponent) => part is T,
  notOne: string,
): T | string {
  const found = componentOf(message, id)
  if (found === undefined) return NOT_ON_PAGE
  const part = recordPartOf(found)
  return part !== null && matches(part) ? part : notOne
}

const isList = (part: PageComponent): part is ListPart => part.component === 'RecordList'
const isTiles = (part: PageComponent): part is TilesPart => part.component === 'Tiles'

/** Changes the list `id`: `edit` answers its new properties, or a sentence that refuses them. */
function changeList(message: PageMessage, id: string, edit: (list: ListPart) => ListPart | string): Edited {
  const list = partOf(message, id, isList, NOT_A_LIST)
  if (typeof list === 'string') return refuse(message, list)
  const next = edit(list)
  return typeof next === 'string' ? refuse(message, next) : done(replaced(message, next))
}

/** Changes the tiles `id`: `edit` answers its new tiles, or a sentence that refuses them. */
function changeTiles(message: PageMessage, id: string, edit: (tiles: readonly TileSpec[]) => readonly TileSpec[] | string): Edited {
  const part = partOf(message, id, isTiles, NOT_TILES)
  if (typeof part === 'string') return refuse(message, part)
  const tiles = edit(part.tiles)
  return typeof tiles === 'string' ? refuse(message, tiles) : done(replaced(message, { ...part, tiles }))
}

/** A `RecordList`'s columns, in the order given (1 to 8). */
export function setColumns(message: PageMessage, id: string, columns: readonly string[]): Edited {
  if (columns.length < MIN_LIST_COLUMNS || columns.length > MAX_LIST_COLUMNS) return refuse(message, COLUMNS_RANGE)
  return changeList(message, id, (list) => ({ ...list, columns: [...columns] }))
}

/** A `RecordList`'s filters (up to 6); none leaves the key out. */
export function setFilters(message: PageMessage, id: string, filters: readonly string[]): Edited {
  if (filters.length > MAX_LIST_FILTERS) return refuse(message, FILTERS_RANGE)
  return changeList(message, id, ({ filters: _previous, ...rest }) => (filters.length === 0 ? rest : { ...rest, filters: [...filters] }))
}

/** A `RecordList`'s sort; undefined leaves the key out. */
export function setSort(message: PageMessage, id: string, sort: SortBy | undefined): Edited {
  return changeList(message, id, ({ sort: _previous, ...rest }) => (sort ? { ...rest, sort: { by: sort.by, order: sort.order } } : rest))
}

/** `values` with `value` added at the end, or taken out when it is there. */
export function toggled(values: readonly string[], value: string): readonly string[] {
  return values.includes(value) ? values.filter((entry) => entry !== value) : [...values, value]
}

export function toggleColumn(message: PageMessage, id: string, field: string): Edited {
  const list = partOf(message, id, isList, NOT_A_LIST)
  return typeof list === 'string' ? refuse(message, list) : setColumns(message, id, toggled(list.columns, field))
}

export function toggleFilter(message: PageMessage, id: string, field: string): Edited {
  const list = partOf(message, id, isList, NOT_A_LIST)
  return typeof list === 'string' ? refuse(message, list) : setFilters(message, id, toggled(list.filters ?? [], field))
}

/** A tile as stored: a tile with no `where` has the key left out. */
function cleanTile(tile: TileSpec): TileSpec {
  return tile.where ? { label: tile.label, type: tile.type, where: tile.where } : { label: tile.label, type: tile.type }
}

/** Adds a tile at the end of a `Tiles` (up to 8). */
export function addTile(message: PageMessage, id: string, tile: TileSpec): Edited {
  return changeTiles(message, id, (tiles) => (tiles.length >= MAX_TILES ? TILES_RANGE : [...tiles, cleanTile(tile)]))
}

/** Replaces the tile at `index`. */
export function changeTile(message: PageMessage, id: string, index: number, tile: TileSpec): Edited {
  return changeTiles(message, id, (tiles) =>
    index < 0 || index >= tiles.length ? NO_SUCH_TILE : tiles.map((existing, at) => (at === index ? cleanTile(tile) : existing)),
  )
}

/** Removes the tile at `index`; the last tile stays. */
export function removeTile(message: PageMessage, id: string, index: number): Edited {
  return changeTiles(message, id, (tiles) => {
    if (index < 0 || index >= tiles.length) return NO_SUCH_TILE
    return tiles.length <= MIN_TILES ? TILES_RANGE : tiles.filter((_, at) => at !== index)
  })
}

/**
 * A heading's or a paragraph's words: the dashboards' `setText` (1 to 120 characters for a heading, 1 to 2,000 for
 * a paragraph). An empty text is held until it is filled, so a person can clear the field and write again.
 */
export function setPartText(message: PageMessage, id: string, text: string): Edited {
  if (text !== NOTHING) return setText(message, id, text)
  const part = componentOf(message, id)
  if (part === undefined) return refuse(message, NOT_ON_PAGE)
  if (part.component !== 'Heading' && part.component !== 'Text') return refuse(message, NOT_WORDS)
  return done(replaced(message, { ...part, text: NOTHING }))
}

export function canAddColumn(columns: readonly string[]): boolean {
  return columns.length < MAX_LIST_COLUMNS
}

export function canRemoveColumn(columns: readonly string[]): boolean {
  return columns.length > MIN_LIST_COLUMNS
}

export function canAddFilter(filters: readonly string[]): boolean {
  return filters.length < MAX_LIST_FILTERS
}

export function canAddTile(tiles: readonly TileSpec[]): boolean {
  return tiles.length < MAX_TILES
}

export function canRemoveTile(tiles: readonly TileSpec[]): boolean {
  return tiles.length > MIN_TILES
}

/** A key order that does not matter, so two messages with the same content compare equal. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`
  if (value !== null && typeof value === 'object') {
    const entries: [string, unknown][] = Object.entries(value)
      .filter(([, entry]) => entry !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    return `{${entries.map(([key, entry]) => `${JSON.stringify(key)}:${canonical(entry)}`).join(',')}}`
  }
  return JSON.stringify(value) ?? 'null'
}

/** True when the two messages say the same: "nothing changed". */
export function sameMessage(a: PageMessage, b: PageMessage): boolean {
  return canonical(a) === canonical(b)
}

/** True when a `Heading`, a `Text` or a tile label holds no text: the server refuses such a page. */
export function hasEmptyText(message: PageMessage): boolean {
  return message.createSurface.components.some((part) => {
    if (part.component === 'Heading' || part.component === 'Text') return part.text === NOTHING
    const tiles = recordPartOf(part)
    return tiles !== null && tiles.component === 'Tiles' && tiles.tiles.some((tile) => tile.label === NOTHING)
  })
}
