/**
 * PRD-300 US-215 — what the editor reads from a dashboard: its list in the frame's words, the source a tile shares,
 * and when the shown version's figures answer a document changed by hand (so the draft route is not asked).
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT, WORKED_FEEDS, dataMessage } from '@/lib/dashboards/__tests__/fixtures'
import { GROUPED_DOCUMENT } from '@/lib/dashboards/__tests__/section-fixtures'
import { componentOf } from '@/lib/dashboards/document'
import { addRow, moveDown, setFeedEvery, setLabel } from '@/lib/dashboards/edit'
import type { PageMessage } from '@/lib/dashboards/types'

import { editorRows, figuresFor, sameDocument, sharedSource } from '../editor-model'

function part(message: PageMessage, id: string) {
  const found = componentOf(message, id)
  if (found === undefined) throw new Error(`no part ${id}`)
  return found
}

describe('editorRows', () => {
  it('lists every part in order, a row’s parts under it, named and kinded in the frame’s words', () => {
    const rows = editorRows(WORKED_DOCUMENT)
    expect(rows.map((row) => [row.component.id, row.depth, row.name, row.kind])).toEqual([
      ['title', 0, 'Orders and tasks this week', 'Heading'],
      ['intro', 0, "Orders come from the shop's connected app every hour. Tasks …", 'Text'],
      ['figures', 0, 'Row 1', 'a row of two'],
      ['orders_count', 1, 'Orders since Monday', 'Stat'],
      ['tasks_chart', 1, 'Tasks by status', 'Chart'],
      ['latest', 0, 'Latest orders', 'Table'],
    ])
  })

  it('offers Move up and Move down only where there is a place to move to, among the part’s own neighbours', () => {
    const moves = Object.fromEntries(editorRows(WORKED_DOCUMENT).map((row) => [row.component.id, [row.canMoveUp, row.canMoveDown]]))
    expect(moves).toEqual({
      title: [false, true],
      intro: [true, true],
      figures: [true, true],
      orders_count: [false, true],
      tasks_chart: [true, false],
      latest: [true, false],
    })
  })

  it('counts the rows in order and names a row by its size', () => {
    const grown = addRow(WORKED_DOCUMENT, 4).message
    const rows = editorRows(grown).filter((row) => row.component.component === 'Columns')
    expect(rows.map((row) => [row.name, row.kind])).toEqual([['Row 1', 'a row of two'], ['Row 2', 'a row of four']])
  })
})

describe('editorRows with sections', () => {
  it('lists a section’s parts under it, a row in a section deeper still, each knowing its section', () => {
    const rows = editorRows(GROUPED_DOCUMENT)
    expect(rows.map((row) => [row.component.id, row.depth, row.section, row.name, row.kind])).toEqual([
      ['title', 0, null, 'Orders and tasks', 'Heading'],
      ['orders', 0, null, 'Orders', 'Section'],
      ['figures', 1, 'orders', 'Row 1', 'a row of two'],
      ['orders_count', 2, 'orders', 'Orders since Monday', 'Stat'],
      ['month', 2, 'orders', 'Orders this month', 'Progress'],
      ['latest_list', 1, 'orders', 'Latest orders', 'List'],
      ['note', 0, null, 'Read every morning.', 'Text'],
      ['week', 0, null, 'This week', 'Section'],
      ['tasks_chart', 1, 'week', 'Tasks by status', 'Chart'],
    ])
  })

  it('offers Move up and Move down into and out of a section, but not out of one that would be left empty', () => {
    const moves = Object.fromEntries(editorRows(GROUPED_DOCUMENT).map((row) => [row.component.id, [row.canMoveUp, row.canMoveDown]]))
    expect(moves.figures).toEqual([true, true])
    expect(moves.latest_list).toEqual([true, true])
    expect(moves.note).toEqual([true, true])
    expect(moves.tasks_chart).toEqual([false, false])
    expect(moves.week).toEqual([true, false])
  })
})

describe('sharedSource', () => {
  it('names a connected app’s source and how many tiles read it', () => {
    const tile = part(WORKED_DOCUMENT, 'orders_count')
    const state = { source: { kind: 'tool' as const, app: 'Shop', name: 'List orders' } }
    const source = sharedSource(WORKED_DOCUMENT, tile, { ...stateOf(), ...state })
    expect(source).toEqual({ key: 'orders', every: 3600, what: 'Shop · List orders', tiles: 2 })
  })

  it('is none for a source read as the page opens, which has no refresh time', () => {
    expect(sharedSource(WORKED_DOCUMENT, part(WORKED_DOCUMENT, 'tasks_chart'), undefined)).toBeNull()
  })
})

describe('figuresFor', () => {
  const figures = dataMessage(42)

  it('gives the shown figures to a change by hand, a new refresh time included', () => {
    const moved = moveDown(WORKED_DOCUMENT, 'orders_count').message
    expect(figuresFor(WORKED_DOCUMENT, moved, figures)).toBe(figures)
    expect(figuresFor(WORKED_DOCUMENT, setFeedEvery(moved, 'orders', 900).message, figures)).toBe(figures)
  })

  it('gives none to a document that reads a source the shown version does not, so its figures are read', () => {
    const refunds = { source: { kind: 'automatos', read: 'board.stats', params: { period: '30d' } }, shape: WORKED_FEEDS.tasks.shape }
    const other: PageMessage = {
      ...WORKED_DOCUMENT,
      createSurface: {
        ...WORKED_DOCUMENT.createSurface,
        metadata: { extensions: { app_automatos_feeds: { ...WORKED_FEEDS, refunds } } },
      },
    }
    expect(figuresFor(WORKED_DOCUMENT, other, figures)).toBeUndefined()
    expect(figuresFor(null, WORKED_DOCUMENT, figures)).toBeUndefined()
  })
})

describe('sameDocument', () => {
  it('tells an unchanged copy from a changed one', () => {
    expect(sameDocument(WORKED_DOCUMENT, { ...WORKED_DOCUMENT })).toBe(true)
    expect(sameDocument(WORKED_DOCUMENT, setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders by week').message)).toBe(false)
  })
})

function stateOf() {
  return {
    status: 'ok' as const,
    fetched_at: null,
    every: 3600,
    error: null,
    data: null,
    took_ms: null,
    tried_at: null,
    describe: { asks: [], shows: 'The orders, newest first.' },
  }
}
