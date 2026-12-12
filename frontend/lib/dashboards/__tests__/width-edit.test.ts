/**
 * PRD-300 D23, D24 (editing in place) — a part's width, a move to a place at a position, and an older dashboard's rows
 * laid out by width. Each returns a new message that keeps the server's rules and never touches the one given, and
 * refuses with a sentence where it cannot.
 */
import { describe, expect, it } from 'vitest'

import { childrenOf, componentOf, feedsOf } from '../document'
import {
  CANNOT_MOVE_ROOT,
  NOT_A_PLACE,
  NOT_A_POSITION,
  NOT_A_WIDTH,
  NOT_INTO_A_ROW,
  NOT_ON_DASHBOARD,
  NO_ROOM_AT_TOP,
  NO_WIDTH,
  ROWS_KEPT,
  ROW_NEEDS_TWO,
  SECTION_IN_SECTION,
  SECTION_KEEPS_ONE,
} from '../labels'
import type { PageComponent, PageMessage } from '../types'
import { flattenRows, moveTo, setWidth, widthOf } from '../width-edit'
import { WORKED_DOCUMENT } from './fixtures'
import { GROUPED_DOCUMENT } from './section-fixtures'

const FROZEN_WORKED = JSON.stringify(WORKED_DOCUMENT)
const FROZEN_GROUPED = JSON.stringify(GROUPED_DOCUMENT)

function children(message: PageMessage, id: string): readonly string[] {
  const component = componentOf(message, id)
  return component === undefined ? [] : childrenOf(component)
}

function part(message: PageMessage, id: string): PageComponent {
  const component = componentOf(message, id)
  if (component === undefined) throw new Error(`no part ${id}`)
  return component
}

function texts(prefix: string, count: number): PageComponent[] {
  return Array.from({ length: count }, (_, index) => ({ id: `${prefix}_${index + 1}`, component: 'Text', text: 'Words.' }))
}

function pageOf(components: readonly PageComponent[]): PageMessage {
  return { ...WORKED_DOCUMENT, createSurface: { ...WORKED_DOCUMENT.createSurface, components } }
}

/** A dashboard whose root holds `top` and the rows after them. */
function withRows(top: readonly PageComponent[], rows: readonly (readonly PageComponent[])[]): PageMessage {
  const rowParts = rows.map((parts, index) => ({ id: `row_${index + 1}`, component: 'Columns', children: parts.map((item) => item.id) }))
  const root = { id: 'root', component: 'Stack', children: [...top.map((item) => item.id), ...rowParts.map((row) => row.id)] }
  return pageOf([root, ...top, ...rowParts, ...rows.flat()])
}

describe('setWidth', () => {
  it('gives a part each of the five widths, a new message each time', () => {
    for (const width of ['quarter', 'third', 'half', 'two-thirds'] as const) {
      const edited = setWidth(WORKED_DOCUMENT, 'latest', width)
      expect(edited.refused).toBeNull()
      expect(part(edited.message, 'latest').width).toBe(width)
      expect(edited.message).not.toBe(WORKED_DOCUMENT)
    }
    expect(JSON.stringify(WORKED_DOCUMENT)).toBe(FROZEN_WORKED)
  })

  it('writes full by leaving the width out, as a part without one is full', () => {
    const half = setWidth(WORKED_DOCUMENT, 'intro', 'half').message
    const full = setWidth(half, 'intro', 'full')
    expect(full.refused).toBeNull()
    expect('width' in part(full.message, 'intro')).toBe(false)
    expect(widthOf(part(full.message, 'intro'))).toBe('full')
    expect(widthOf(part(half, 'intro'))).toBe('half')
  })

  it('gives a heading, a row and a section a width, but not the dashboard itself', () => {
    expect(setWidth(WORKED_DOCUMENT, 'title', 'third').refused).toBeNull()
    expect(setWidth(WORKED_DOCUMENT, 'figures', 'half').refused).toBeNull()
    expect(setWidth(GROUPED_DOCUMENT, 'week', 'half').refused).toBeNull()
    expect(setWidth(WORKED_DOCUMENT, 'root', 'half')).toEqual({ message: WORKED_DOCUMENT, refused: NO_WIDTH })
  })

  it('refuses a width that is not one of the five, and a part that is not there', () => {
    const wide = 'wide' as unknown as 'full'
    expect(setWidth(WORKED_DOCUMENT, 'latest', wide)).toEqual({ message: WORKED_DOCUMENT, refused: NOT_A_WIDTH })
    expect(setWidth(WORKED_DOCUMENT, 'ghost', 'half').refused).toBe(NOT_ON_DASHBOARD)
  })
})

describe('moveTo', () => {
  it('moves a part to a position among the dashboard’s own parts', () => {
    const edited = moveTo(WORKED_DOCUMENT, 'latest', 'root', 0)
    expect(edited.refused).toBeNull()
    expect(children(edited.message, 'root')).toEqual(['latest', 'title', 'intro', 'figures'])
    expect(JSON.stringify(WORKED_DOCUMENT)).toBe(FROZEN_WORKED)
  })

  it('counts the position once the part is taken out, and puts it last past the end', () => {
    expect(children(moveTo(WORKED_DOCUMENT, 'title', 'root', 2).message, 'root')).toEqual(['intro', 'figures', 'title', 'latest'])
    expect(children(moveTo(WORKED_DOCUMENT, 'title', 'root', 99).message, 'root')).toEqual(['intro', 'figures', 'latest', 'title'])
  })

  it('moves a part into a section and out of one', () => {
    const into = moveTo(GROUPED_DOCUMENT, 'note', 'week', 0)
    expect(into.refused).toBeNull()
    expect(children(into.message, 'week')).toEqual(['note', 'tasks_chart'])
    expect(children(into.message, 'root')).toEqual(['title', 'orders', 'week'])

    const out = moveTo(GROUPED_DOCUMENT, 'latest_list', 'root', 1)
    expect(children(out.message, 'orders')).toEqual(['figures'])
    expect(children(out.message, 'root')).toEqual(['title', 'latest_list', 'orders', 'note', 'week'])
    expect(JSON.stringify(GROUPED_DOCUMENT)).toBe(FROZEN_GROUPED)
  })

  it('never puts a part into a row or a tile, nor a section into a section', () => {
    expect(moveTo(GROUPED_DOCUMENT, 'note', 'figures', 0)).toEqual({ message: GROUPED_DOCUMENT, refused: NOT_INTO_A_ROW })
    expect(moveTo(GROUPED_DOCUMENT, 'note', 'tasks_chart', 0).refused).toBe(NOT_A_PLACE)
    expect(moveTo(GROUPED_DOCUMENT, 'week', 'orders', 0).refused).toBe(SECTION_IN_SECTION)
    expect(moveTo(GROUPED_DOCUMENT, 'orders', 'orders', 0).refused).toBe(SECTION_IN_SECTION)
  })

  it('keeps a row’s two parts, a section’s one and the dashboard’s twenty', () => {
    expect(moveTo(GROUPED_DOCUMENT, 'orders_count', 'root', 0).refused).toBe(ROW_NEEDS_TWO)
    expect(moveTo(GROUPED_DOCUMENT, 'tasks_chart', 'root', 0).refused).toBe(SECTION_KEEPS_ONE)
    const inside = texts('inside', 2)
    const top = texts('top', 19)
    const full = pageOf([
      { id: 'root', component: 'Stack', children: [...top.map((item) => item.id), 'group'] },
      { id: 'group', component: 'Section', title: 'Group', children: inside.map((item) => item.id) },
      ...top,
      ...inside,
    ])
    expect(moveTo(full, 'inside_1', 'root', 0).refused).toBe(NO_ROOM_AT_TOP)
  })

  it('refuses the dashboard itself, a place that is not there and a position that is not one', () => {
    expect(moveTo(WORKED_DOCUMENT, 'root', 'root', 0).refused).toBe(CANNOT_MOVE_ROOT)
    expect(moveTo(WORKED_DOCUMENT, 'latest', 'ghost', 0).refused).toBe(NOT_ON_DASHBOARD)
    expect(moveTo(WORKED_DOCUMENT, 'ghost', 'root', 0).refused).toBe(NOT_ON_DASHBOARD)
    expect(moveTo(WORKED_DOCUMENT, 'latest', 'root', -1).refused).toBe(NOT_A_POSITION)
    expect(moveTo(WORKED_DOCUMENT, 'latest', 'root', 1.5).refused).toBe(NOT_A_POSITION)
  })
})

describe('flattenRows', () => {
  it('replaces a row of two, where it stood, by its parts at half width each, and removes the row', () => {
    const edited = flattenRows(WORKED_DOCUMENT)
    expect(edited.refused).toBeNull()
    expect(children(edited.message, 'root')).toEqual(['title', 'intro', 'orders_count', 'tasks_chart', 'latest'])
    expect(componentOf(edited.message, 'figures')).toBeUndefined()
    expect([part(edited.message, 'orders_count').width, part(edited.message, 'tasks_chart').width]).toEqual(['half', 'half'])
    expect('width' in part(edited.message, 'latest')).toBe(false)
    expect(feedsOf(edited.message)).toEqual(feedsOf(WORKED_DOCUMENT))
    expect(JSON.stringify(WORKED_DOCUMENT)).toBe(FROZEN_WORKED)
  })

  it('gives each part a third in a row of three and a quarter in a row of four, keeping a width it had', () => {
    const three = texts('three', 3)
    const four = texts('four', 4).map((item, index) => (index === 0 ? { ...item, width: 'half' } : item))
    const edited = flattenRows(withRows([], [three, four]))
    expect(children(edited.message, 'root')).toEqual([...three, ...four].map((item) => item.id))
    expect(three.map((item) => part(edited.message, item.id).width)).toEqual(['third', 'third', 'third'])
    expect(four.map((item) => part(edited.message, item.id).width)).toEqual(['half', 'quarter', 'quarter', 'quarter'])
  })

  it('gives no width to a Stack in a row, which takes none, and leaves the row’s other part its width', () => {
    const message = pageOf([
      { id: 'root', component: 'Stack', children: ['row'] },
      { id: 'row', component: 'Columns', children: ['inner', 'note'] },
      { id: 'inner', component: 'Stack', children: ['words'] },
      { id: 'words', component: 'Text', text: 'Words.' },
      { id: 'note', component: 'Text', text: 'Beside.' },
    ])
    const edited = flattenRows(message)
    expect(children(edited.message, 'root')).toEqual(['inner', 'note'])
    expect('width' in part(edited.message, 'inner')).toBe(false)
    expect(part(edited.message, 'note').width).toBe('half')
  })

  it('takes apart a row inside a section', () => {
    const edited = flattenRows(GROUPED_DOCUMENT)
    expect(edited.refused).toBeNull()
    expect(children(edited.message, 'orders')).toEqual(['orders_count', 'month', 'latest_list'])
    expect(part(edited.message, 'month').width).toBe('half')
    expect(JSON.stringify(GROUPED_DOCUMENT)).toBe(FROZEN_GROUPED)
  })

  it('takes apart a row inside a row in turn', () => {
    const inner = texts('inner', 2)
    const message = pageOf([
      { id: 'root', component: 'Stack', children: ['outer'] },
      { id: 'outer', component: 'Columns', children: ['nested', 'side'] },
      { id: 'nested', component: 'Columns', children: inner.map((item) => item.id) },
      { id: 'side', component: 'Text', text: 'Beside.' },
      ...inner,
    ])
    const edited = flattenRows(message)
    expect(edited.refused).toBeNull()
    expect(children(edited.message, 'root')).toEqual(['inner_1', 'inner_2', 'side'])
    expect(edited.message.createSurface.components.some((item) => item.component === 'Columns')).toBe(false)
  })

  it('answers a dashboard with no row unchanged', () => {
    const once = flattenRows(WORKED_DOCUMENT).message
    const again = flattenRows(once)
    expect(again).toEqual({ message: once, refused: null })
  })

  it('leaves a row whose parts would put more than twenty parts in one place, and says so', () => {
    const top = texts('top', 16)
    const fits = texts('fits', 2)
    const stays = texts('stays', 4)
    const edited = flattenRows(withRows(top, [fits, stays]))
    expect(edited.refused).toBe(ROWS_KEPT)
    expect(children(edited.message, 'root')).toEqual([...top.map((item) => item.id), 'fits_1', 'fits_2', 'row_2'])
    expect(children(edited.message, 'row_2')).toEqual(stays.map((item) => item.id))
    expect(children(edited.message, 'root')).toHaveLength(19)
  })
})
