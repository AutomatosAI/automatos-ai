/**
 * PRD-288 Wave 3 (§11.4) — pure edits to one component's properties in a page document: a list's
 * columns, filters and sort, a Tiles' tiles, a heading's or paragraph's text. Each takes a
 * `PageDocument` and returns a NEW one; the argument is never changed. An edit that would pass a
 * cap of the catalogue returns the document it was given (the editor disables those buttons with
 * the `can…` functions). The shape of the page (order, add, remove) is in `document-tree.ts`.
 */
import type { PageComponent, PageDocument, SortBy, TileSpec } from '../types'
import {
  MAX_HEADING_LENGTH,
  MAX_LIST_COLUMNS,
  MAX_LIST_FILTERS,
  MAX_TEXT_LENGTH,
  MAX_TILES,
  MIN_LIST_COLUMNS,
  MIN_TILES,
} from './caps'

type RecordListComponent = Extract<PageComponent, { readonly component: 'RecordList' }>
type TilesComponent = Extract<PageComponent, { readonly component: 'Tiles' }>

function change<T extends PageComponent>(
  doc: PageDocument,
  id: string,
  matches: (component: PageComponent) => component is T,
  edit: (component: T) => PageComponent,
): PageDocument {
  const target = doc.components.find((component) => component.id === id)
  if (!target || !matches(target)) return doc
  const edited = edit(target)
  if (edited === target) return doc
  return {
    ...doc,
    components: doc.components.map((component) => (component === target ? edited : component)),
  }
}

const isList = (c: PageComponent): c is RecordListComponent => c.component === 'RecordList'
const isTiles = (c: PageComponent): c is TilesComponent => c.component === 'Tiles'

/** A `RecordList`'s columns, in the order given (1 to 8). */
export function setColumns(doc: PageDocument, id: string, columns: readonly string[]): PageDocument {
  if (columns.length < MIN_LIST_COLUMNS || columns.length > MAX_LIST_COLUMNS) return doc
  return change(doc, id, isList, (list) => ({ ...list, columns: [...columns] }))
}

/** A `RecordList`'s filters (up to 6); none leaves the key out. */
export function setFilters(doc: PageDocument, id: string, filters: readonly string[]): PageDocument {
  if (filters.length > MAX_LIST_FILTERS) return doc
  return change(doc, id, isList, (list) => {
    const { filters: _previous, ...rest } = list
    return filters.length === 0 ? rest : { ...rest, filters: [...filters] }
  })
}

/** A `RecordList`'s sort; undefined leaves the key out. */
export function setSort(doc: PageDocument, id: string, sort: SortBy | undefined): PageDocument {
  return change(doc, id, isList, (list) => {
    const { sort: _previous, ...rest } = list
    return sort ? { ...rest, sort: { by: sort.by, order: sort.order } } : rest
  })
}

/** `values` with `value` added at the end, or taken out when it is there. */
export function toggled(values: readonly string[], value: string): readonly string[] {
  return values.includes(value) ? values.filter((entry) => entry !== value) : [...values, value]
}

export function toggleColumn(doc: PageDocument, id: string, field: string): PageDocument {
  const list = doc.components.find((component) => component.id === id)
  return list && isList(list) ? setColumns(doc, id, toggled(list.columns, field)) : doc
}

export function toggleFilter(doc: PageDocument, id: string, field: string): PageDocument {
  const list = doc.components.find((component) => component.id === id)
  return list && isList(list) ? setFilters(doc, id, toggled(list.filters ?? [], field)) : doc
}

/** Adds a tile at the end of a `Tiles` (up to 8). */
export function addTile(doc: PageDocument, id: string, tile: TileSpec): PageDocument {
  return change(doc, id, isTiles, (tiles) =>
    tiles.tiles.length >= MAX_TILES ? tiles : { ...tiles, tiles: [...tiles.tiles, tile] },
  )
}

/** Replaces the tile at `index`; a tile with no `where` has the key left out. */
export function changeTile(doc: PageDocument, id: string, index: number, tile: TileSpec): PageDocument {
  return change(doc, id, isTiles, (tiles) => {
    if (index < 0 || index >= tiles.tiles.length) return tiles
    const clean: TileSpec = tile.where ? { label: tile.label, type: tile.type, where: tile.where } : { label: tile.label, type: tile.type }
    return { ...tiles, tiles: tiles.tiles.map((existing, at) => (at === index ? clean : existing)) }
  })
}

/** Removes the tile at `index`; the last tile stays. */
export function removeTile(doc: PageDocument, id: string, index: number): PageDocument {
  return change(doc, id, isTiles, (tiles) =>
    tiles.tiles.length <= MIN_TILES || index < 0 || index >= tiles.tiles.length
      ? tiles
      : { ...tiles, tiles: tiles.tiles.filter((_, at) => at !== index) },
  )
}

/** The text of a `Heading` (up to 120 characters) or a `Text` (up to 2,000). */
export function setText(doc: PageDocument, id: string, text: string): PageDocument {
  return change(
    doc,
    id,
    (c): c is Extract<PageComponent, { readonly text: string }> => c.component === 'Heading' || c.component === 'Text',
    (component) => {
      const max = component.component === 'Heading' ? MAX_HEADING_LENGTH : MAX_TEXT_LENGTH
      return [...text].length > max ? component : { ...component, text }
    },
  )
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

/** A key order that does not matter, so two documents with the same content compare equal. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(',')}]`
  if (value !== null && typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>)
      .filter(([, entry]) => entry !== undefined)
      .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))
    return `{${entries.map(([key, entry]) => `${JSON.stringify(key)}:${canonical(entry)}`).join(',')}}`
  }
  return JSON.stringify(value) ?? 'null'
}

/** True when the two documents say the same: "nothing changed". */
export function sameDocument(a: PageDocument, b: PageDocument): boolean {
  return canonical(a) === canonical(b)
}

/** The document without the `locked` key: a workspace's version never carries it (a module's default may). */
export function withoutLocked(doc: PageDocument): PageDocument {
  const { locked: _locked, ...rest } = doc
  return rest
}

/** True when a `Heading`, a `Text` or a tile label holds no text: the server refuses such a document. */
export function hasEmptyText(doc: PageDocument): boolean {
  return doc.components.some((component) => {
    if (component.component === 'Heading' || component.component === 'Text') return component.text === ''
    if (component.component === 'Tiles') return component.tiles.some((tile) => tile.label === '')
    return false
  })
}
