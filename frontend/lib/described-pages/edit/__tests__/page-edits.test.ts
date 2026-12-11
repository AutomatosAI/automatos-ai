/**
 * PRD-288 Wave 3 (§11.4) on PRD-300's message (US-221): the record components' own edits, in the dashboards' form
 * `(message, …) => {message, refused}`. Each answers a new message and never changes the one given (each one here is
 * deep frozen); an edit past a cap answers the message it was given and one sentence.
 */
import { describe, expect, it } from 'vitest'

import type { PageMessage } from '@/lib/dashboards/types'

import {
  COLUMNS_RANGE,
  FILTERS_RANGE,
  NOT_A_LIST,
  NOT_ON_PAGE,
  NOT_TILES,
  NO_SUCH_TILE,
  TILES_RANGE,
} from '../labels'
import {
  addTile,
  canAddColumn,
  canAddFilter,
  canAddTile,
  canRemoveColumn,
  canRemoveTile,
  changeTile,
  hasEmptyText,
  removeTile,
  sameMessage,
  setColumns,
  setFilters,
  setPartText,
  setSort,
  toggleColumn,
  toggleFilter,
} from '../page-edits'
import { DOCUMENT, deepFreeze, messageOf, partsOf } from './page-fixtures'

const frozen = (): PageMessage => deepFreeze(structuredClone(DOCUMENT))
const part = (message: PageMessage, id: string): Readonly<Record<string, unknown>> =>
  partsOf(message).find((candidate) => candidate.id === id) ?? {}
const tilesOf = (message: PageMessage): unknown[] => {
  const tiles = part(message, 'counts').tiles
  return Array.isArray(tiles) ? tiles : []
}

describe('list edits', () => {
  it('sets columns, filters and sort in a new message', () => {
    const message = frozen()
    const columns = setColumns(message, 'open', ['summary', 'status'])
    const filters = setFilters(columns.message, 'open', ['severity'])
    const sorted = setSort(filters.message, 'open', { by: 'created_at', order: 'asc' })
    expect([columns.refused, filters.refused, sorted.refused]).toEqual([null, null, null])
    expect(part(sorted.message, 'open')).toMatchObject({
      columns: ['summary', 'status'],
      filters: ['severity'],
      sort: { by: 'created_at', order: 'asc' },
    })
    expect(part(message, 'open').columns).toEqual(['summary', 'severity'])
  })

  it('leaves the key out for no filters and no sort', () => {
    const next = setSort(setFilters(frozen(), 'open', []).message, 'open', undefined).message
    expect('filters' in part(next, 'open')).toBe(false)
    expect('sort' in part(next, 'open')).toBe(false)
  })

  it('keeps the caps: 1 to 8 columns, up to 6 filters', () => {
    const message = frozen()
    expect(setColumns(message, 'open', [])).toEqual({ message, refused: COLUMNS_RANGE })
    expect(setColumns(message, 'open', 'abcdefghi'.split(''))).toEqual({ message, refused: COLUMNS_RANGE })
    expect(setFilters(message, 'open', 'abcdefg'.split(''))).toEqual({ message, refused: FILTERS_RANGE })
    expect(canAddColumn(['a'])).toBe(true)
    expect(canAddColumn('abcdefgh'.split(''))).toBe(false)
    expect(canRemoveColumn(['a'])).toBe(false)
    expect(canAddFilter('abcdef'.split(''))).toBe(false)
  })

  it('toggles a column and a filter, and refuses a part that is not a list', () => {
    const message = frozen()
    expect(part(toggleColumn(message, 'open', 'status').message, 'open').columns).toEqual(['summary', 'severity', 'status'])
    expect(part(toggleColumn(message, 'open', 'severity').message, 'open').columns).toEqual(['summary'])
    expect(part(toggleFilter(message, 'open', 'severity').message, 'open').filters).toEqual(['status', 'severity'])
    expect(toggleColumn(message, 'counts', 'x')).toEqual({ message, refused: NOT_A_LIST })
    expect(toggleColumn(message, 'ghost', 'x')).toEqual({ message, refused: NOT_ON_PAGE })
  })
})

function withTiles(count: number): PageMessage {
  const tiles = Array.from({ length: count }, (_, index) => ({ label: `T${index}`, type: 'incident' }))
  return deepFreeze(messageOf(partsOf(DOCUMENT).map((component) => (component.id === 'counts' ? { ...component, tiles } : component))))
}

describe('tile edits', () => {
  it('adds, changes and removes a tile', () => {
    const message = frozen()
    const added = addTile(message, 'counts', { label: 'Closed', type: 'incident', where: { status: 'closed' } }).message
    expect(tilesOf(added)).toHaveLength(3)
    const changed = changeTile(added, 'counts', 1, { label: 'Everything', type: 'incident' }).message
    expect(tilesOf(changed)[1]).toEqual({ label: 'Everything', type: 'incident' })
    expect(tilesOf(removeTile(changed, 'counts', 0).message)).toHaveLength(2)
    expect(tilesOf(message)).toHaveLength(2)
  })

  it('keeps 1 to 8 tiles', () => {
    const one = withTiles(1)
    expect(removeTile(one, 'counts', 0)).toEqual({ message: one, refused: TILES_RANGE })
    const eight = withTiles(8)
    expect(addTile(eight, 'counts', { label: 'x', type: 'incident' })).toEqual({ message: eight, refused: TILES_RANGE })
    expect(canAddTile(Array(8).fill({ label: 'x', type: 't' }))).toBe(false)
    expect(canRemoveTile([{ label: 'x', type: 't' }])).toBe(false)
  })

  it('refuses an index that is not there, and a part that holds no tiles', () => {
    const message = frozen()
    expect(changeTile(message, 'counts', 9, { label: 'x', type: 'incident' })).toEqual({ message, refused: NO_SUCH_TILE })
    expect(removeTile(message, 'counts', 9)).toEqual({ message, refused: NO_SUCH_TILE })
    expect(addTile(message, 'open', { label: 'x', type: 'incident' })).toEqual({ message, refused: NOT_TILES })
  })
})

describe('words, empty text and sameMessage', () => {
  it('sets the words of a Text through the dashboards’ edit, and refuses words over the cap or on a list', () => {
    const message = frozen()
    expect(part(setPartText(message, 'intro', 'Hi').message, 'intro').text).toBe('Hi')
    const tooLong = setPartText(message, 'intro', 'x'.repeat(2001))
    expect(tooLong.message).toBe(message)
    expect(tooLong.refused).not.toBeNull()
    expect(setPartText(message, 'open', 'x').refused).not.toBeNull()
  })

  it('holds an empty heading, paragraph or tile label while it is written, and says the page has empty text', () => {
    const message = frozen()
    expect(hasEmptyText(message)).toBe(false)
    const cleared = setPartText(message, 'intro', '')
    expect(cleared.refused).toBeNull()
    expect(part(cleared.message, 'intro').text).toBe('')
    expect(hasEmptyText(cleared.message)).toBe(true)
    const unlabelled = changeTile(message, 'counts', 0, { label: '', type: 'incident' })
    expect(unlabelled.refused).toBeNull()
    expect(hasEmptyText(unlabelled.message)).toBe(true)
  })

  it('knows when nothing changed, whatever the key order', () => {
    const surface = DOCUMENT.createSurface
    const reordered: PageMessage = {
      createSurface: { components: surface.components.map((component) => ({ ...component })), catalogId: surface.catalogId, surfaceId: surface.surfaceId },
      version: '1.0',
    }
    expect(sameMessage(DOCUMENT, reordered)).toBe(true)
    expect(sameMessage(DOCUMENT, setPartText(DOCUMENT, 'intro', 'Other').message)).toBe(false)
  })
})
