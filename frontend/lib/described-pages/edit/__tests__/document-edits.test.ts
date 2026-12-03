import { describe, expect, it } from 'vitest'

import type { PageDocument } from '@/lib/described-pages/types'
import {
  addTile,
  canAddColumn,
  canAddFilter,
  canAddTile,
  canRemoveColumn,
  canRemoveTile,
  changeTile,
  removeTile,
  sameDocument,
  setColumns,
  setFilters,
  setSort,
  setText,
  toggleColumn,
  toggleFilter,
} from '../document-edits'
import { DOCUMENT, deepFreeze } from './page-fixtures'

const frozen = (): PageDocument => deepFreeze(structuredClone(DOCUMENT))
const part = (doc: PageDocument, id: string) => doc.components.find((c) => c.id === id) as Record<string, unknown>

describe('list edits', () => {
  it('sets columns, filters and sort in a new document', () => {
    const doc = frozen()
    const next = setSort(setFilters(setColumns(doc, 'open', ['summary', 'status']), 'open', ['severity']), 'open', {
      by: 'created_at',
      order: 'asc',
    })
    expect(part(next, 'open')).toMatchObject({ columns: ['summary', 'status'], filters: ['severity'], sort: { by: 'created_at', order: 'asc' } })
    expect(part(doc, 'open').columns).toEqual(['summary', 'severity'])
  })

  it('leaves the key out for no filters and no sort', () => {
    const next = setSort(setFilters(frozen(), 'open', []), 'open', undefined)
    expect('filters' in part(next, 'open')).toBe(false)
    expect('sort' in part(next, 'open')).toBe(false)
  })

  it('keeps the caps: 1 to 8 columns, up to 6 filters', () => {
    const doc = frozen()
    expect(setColumns(doc, 'open', [])).toBe(doc)
    expect(setColumns(doc, 'open', 'abcdefghi'.split(''))).toBe(doc)
    expect(setFilters(doc, 'open', 'abcdefg'.split(''))).toBe(doc)
    expect(canAddColumn(['a'])).toBe(true)
    expect(canAddColumn('abcdefgh'.split(''))).toBe(false)
    expect(canRemoveColumn(['a'])).toBe(false)
    expect(canAddFilter('abcdef'.split(''))).toBe(false)
  })

  it('toggles a column and a filter', () => {
    const doc = frozen()
    expect(part(toggleColumn(doc, 'open', 'status'), 'open').columns).toEqual(['summary', 'severity', 'status'])
    expect(part(toggleColumn(doc, 'open', 'severity'), 'open').columns).toEqual(['summary'])
    expect(part(toggleFilter(doc, 'open', 'severity'), 'open').filters).toEqual(['status', 'severity'])
    expect(toggleColumn(doc, 'counts', 'x')).toBe(doc)
  })
})

describe('tile edits', () => {
  it('adds, changes and removes a tile', () => {
    const doc = frozen()
    const added = addTile(doc, 'counts', { label: 'Closed', type: 'incident', where: { status: 'closed' } })
    expect((part(added, 'counts').tiles as unknown[]).length).toBe(3)
    const changed = changeTile(added, 'counts', 1, { label: 'Everything', type: 'incident' })
    expect((part(changed, 'counts').tiles as unknown[])[1]).toEqual({ label: 'Everything', type: 'incident' })
    const removed = removeTile(changed, 'counts', 0)
    expect((part(removed, 'counts').tiles as unknown[]).length).toBe(2)
    expect((part(doc, 'counts').tiles as unknown[]).length).toBe(2)
  })

  it('keeps 1 to 8 tiles', () => {
    const one = setTilesTo(1)
    expect(removeTile(one, 'counts', 0)).toBe(one)
    const eight = setTilesTo(8)
    expect(addTile(eight, 'counts', { label: 'x', type: 'incident' })).toBe(eight)
    expect(canAddTile(Array(8).fill({ label: 'x', type: 't' }))).toBe(false)
    expect(canRemoveTile([{ label: 'x', type: 't' }])).toBe(false)
  })

  it('ignores an index that is not there', () => {
    const doc = frozen()
    expect(changeTile(doc, 'counts', 9, { label: 'x', type: 'incident' })).toEqual(doc)
    expect(removeTile(doc, 'counts', 9)).toEqual(doc)
  })
})

function setTilesTo(n: number): PageDocument {
  const tiles = Array.from({ length: n }, (_, i) => ({ label: `T${i}`, type: 'incident' }))
  return deepFreeze({
    ...DOCUMENT,
    components: DOCUMENT.components.map((c) => (c.id === 'counts' ? { ...c, tiles } : c)),
  } as PageDocument)
}

describe('text and sameDocument', () => {
  it('sets the text of a Text and refuses a text over the cap', () => {
    const doc = frozen()
    expect(part(setText(doc, 'intro', 'Hi'), 'intro').text).toBe('Hi')
    expect(setText(doc, 'intro', 'x'.repeat(2001))).toBe(doc)
    expect(setText(doc, 'open', 'x')).toBe(doc)
  })

  it('knows when nothing changed, whatever the key order', () => {
    const reordered = { components: [...DOCUMENT.components].map((c) => ({ ...c })), format: DOCUMENT.format } as PageDocument
    expect(sameDocument(DOCUMENT, reordered)).toBe(true)
    expect(sameDocument(DOCUMENT, setText(DOCUMENT, 'intro', 'Other'))).toBe(false)
  })
})
