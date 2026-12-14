/**
 * PRD-300 D24 — what an edit frame reads, pure: where a drop lands by where the pointer is on a part (beside a part,
 * above or under a wide one, into a section's body), the move a drop makes (before or after a part among its place's
 * parts, beside a row the editor kept, at the end of a section, refused into a section for a section), what clicking a
 * title changes, and how many lines a frame's controls take at its width.
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { GROUPED_DOCUMENT } from '@/lib/dashboards/__tests__/section-fixtures'
import { childrenOf, componentOf } from '@/lib/dashboards/document'
import { LABEL_FIELD, SECTION_IN_SECTION, TITLE_FIELD, WORDS_FIELD } from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import {
  BAR_COLOUR_CHIPS_PX,
  KIND_SELECT_PX,
  WIDTH_CHIPS_PX,
  bandLines,
  barColouringOf,
  chipGroups,
  dropMove,
  dropPlace,
  takesBarColours,
  titleEditOf,
} from '../in-place-model'

const TILE = { left: 100, top: 50, width: 300, height: 200 }
const WIDE = { left: 0, top: 0, width: 1200, height: 60 }
const SECTION = { left: 0, top: 0, width: 1200, height: 400 }

function part(message: PageMessage, id: string) {
  const found = componentOf(message, id)
  if (found === undefined) throw new Error(`no part ${id}`)
  return found
}

function order(message: PageMessage, id = 'root'): readonly string[] {
  return childrenOf(part(message, id))
}

describe('dropPlace', () => {
  it('lands before a part on its left half and after it on its right half', () => {
    expect(dropPlace(TILE, { x: 120, y: 240 }, false)).toEqual({ place: 'before', axis: 'x' })
    expect(dropPlace(TILE, { x: 380, y: 60 }, false)).toEqual({ place: 'after', axis: 'x' })
  })

  it('lands above a wide part on its top half and under it on its bottom half', () => {
    expect(dropPlace(WIDE, { x: 1100, y: 10 }, false)).toEqual({ place: 'before', axis: 'y' })
    expect(dropPlace(WIDE, { x: 10, y: 50 }, false)).toEqual({ place: 'after', axis: 'y' })
  })

  it('lands in a section on its body, and before or after it on its top and bottom edges', () => {
    expect(dropPlace(SECTION, { x: 600, y: 200 }, true)).toEqual({ place: 'into', axis: 'y' })
    expect(dropPlace(SECTION, { x: 600, y: 10 }, true)).toEqual({ place: 'before', axis: 'y' })
    expect(dropPlace(SECTION, { x: 600, y: 390 }, true)).toEqual({ place: 'after', axis: 'y' })
  })
})

describe('dropMove', () => {
  const flat = flattenRows(WORKED_DOCUMENT).message

  it('puts a part before or after another among its place’s parts', () => {
    expect(order(dropMove(flat, 'latest', { id: 'orders_count', place: 'before' }).message)).toEqual([
      'title', 'intro', 'latest', 'orders_count', 'tasks_chart',
    ])
    expect(order(dropMove(flat, 'title', { id: 'tasks_chart', place: 'after' }).message)).toEqual([
      'intro', 'orders_count', 'tasks_chart', 'title', 'latest',
    ])
  })

  it('changes nothing for a part dropped on itself', () => {
    const dropped = dropMove(flat, 'intro', { id: 'intro', place: 'after' })
    expect(dropped).toEqual({ message: flat, refused: null })
  })

  it('puts a part dropped on a row the editor kept beside the row, never in it', () => {
    const moved = dropMove(WORKED_DOCUMENT, 'latest', { id: 'tasks_chart', place: 'before' })
    expect(moved.refused).toBeNull()
    expect(order(moved.message)).toEqual(['title', 'intro', 'latest', 'figures'])
    expect(order(moved.message, 'figures')).toEqual(['orders_count', 'tasks_chart'])
  })

  it('puts a part dropped into a section at its end, and out of one beside a part outside it', () => {
    const grouped = flattenRows(GROUPED_DOCUMENT).message
    expect(order(dropMove(grouped, 'note', { id: 'week', place: 'into' }).message, 'week')).toEqual(['tasks_chart', 'note'])
    const out = dropMove(grouped, 'latest_list', { id: 'note', place: 'after' }).message
    expect(order(out)).toEqual(['title', 'orders', 'note', 'latest_list', 'week'])
    expect(order(out, 'orders')).toEqual(['orders_count', 'month'])
  })

  it('refuses a section dropped into another, and changes nothing', () => {
    const grouped = flattenRows(GROUPED_DOCUMENT).message
    expect(dropMove(grouped, 'week', { id: 'orders', place: 'into' })).toEqual({ message: grouped, refused: SECTION_IN_SECTION })
    expect(dropMove(grouped, 'week', { id: 'latest_list', place: 'after' }).refused).toBe(SECTION_IN_SECTION)
  })
})

describe('titleEditOf', () => {
  it('changes a tile’s label, a section’s title and a heading’s words, and nothing for a paragraph', () => {
    const flat = flattenRows(GROUPED_DOCUMENT).message
    const label = titleEditOf(part(flat, 'orders_count'))
    expect(label?.label).toBe(LABEL_FIELD)
    expect(part(label?.edit('Paid orders')(flat).message ?? flat, 'orders_count').label).toBe('Paid orders')
    const title = titleEditOf(part(flat, 'week'))
    expect(title?.label).toBe(TITLE_FIELD)
    expect(part(title?.edit('Next week')(flat).message ?? flat, 'week').title).toBe('Next week')
    const words = titleEditOf(part(flat, 'title'))
    expect(words?.label).toBe(WORDS_FIELD)
    expect(part(words?.edit('Orders')(flat).message ?? flat, 'title').text).toBe('Orders')
    expect(titleEditOf(part(flat, 'note'))).toBeNull()
  })
})

describe('bandLines', () => {
  const flat = flattenRows(WORKED_DOCUMENT).message

  it('gives a chart its width chips and kind chooser, a bar chart of one series its colour chips, a part of a row none of its widths', () => {
    expect(chipGroups(part(flat, 'tasks_chart'), false)).toEqual([WIDTH_CHIPS_PX, KIND_SELECT_PX, BAR_COLOUR_CHIPS_PX])
    expect(chipGroups({ ...part(flat, 'tasks_chart'), kind: 'line' }, false)).toEqual([WIDTH_CHIPS_PX, KIND_SELECT_PX])
    expect(chipGroups({ ...part(flat, 'tasks_chart'), kind: 'heatmap' }, false)).toEqual([WIDTH_CHIPS_PX, KIND_SELECT_PX])
    expect(chipGroups(part(flat, 'latest'), false)).toEqual([WIDTH_CHIPS_PX])
    expect(chipGroups(part(WORKED_DOCUMENT, 'orders_count'), true)).toEqual([])
  })

  it('takes one line until measured or where the chips fit, and more where the part is narrow', () => {
    const chart = [WIDTH_CHIPS_PX, KIND_SELECT_PX]
    expect(bandLines(chart, null)).toBe(1)
    expect(bandLines(chart, 1200)).toBe(1)
    // The kind chooser is one select of fixed width, so a chart's controls fit one line where the old chips took two.
    expect(KIND_SELECT_PX).toBe(132)
    expect(bandLines(chart, 450)).toBe(1)
    expect(bandLines(chart, 400)).toBe(2)
    expect(bandLines(chart, 200)).toBe(3)
    expect(bandLines([], 200)).toBe(1)
  })
})

describe("a bar chart's colour chips (12 Dec)", () => {
  const chart = part(WORKED_DOCUMENT, 'tasks_chart')
  const twoSeries = { ...chart, series: [{ label: 'Open', points: [] }, { label: 'Done', points: [] }] }

  it('are on a chart of bars with one series only', () => {
    expect(takesBarColours(chart)).toBe(true)
    expect(takesBarColours({ ...chart, kind: 'line' })).toBe(false)
    expect(takesBarColours({ ...chart, kind: 'parts' })).toBe(false)
    expect(takesBarColours(twoSeries)).toBe(false)
    expect(takesBarColours(part(WORKED_DOCUMENT, 'latest'))).toBe(false)
  })

  it('press "each" only when colourEachBar is written on', () => {
    expect(barColouringOf(chart)).toBe('one')
    expect(barColouringOf({ ...chart, colourEachBar: true })).toBe('each')
    expect(barColouringOf({ ...chart, colourEachBar: false })).toBe('one')
  })
})
