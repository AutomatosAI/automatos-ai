/**
 * PRD-300 US-209 — reading a page message, and each edit by hand: it returns a new message that keeps the server's
 * rules, never touches the one given, and refuses with a sentence where it cannot.
 */
import { describe, expect, it } from 'vitest'

import {
  childrenOf,
  componentOf,
  feedKeyOf,
  feedsOf,
  hasToolFeed,
  parentOf,
  partsUnder,
  tilesOfFeed,
} from '../document'
import {
  addHeading,
  addParagraph,
  addRow,
  moveDown,
  moveUp,
  removePart,
  setColourEachBar,
  setFeedEvery,
  setGoodDirection,
  setLabel,
  setTableLimit,
  setText,
} from '../edit'
import { setChartKind } from '../chart-edit'
import { NOT_A_CHART_COLOURS } from '../labels-in-place'
import type { PageComponent, PageMessage } from '../types'
import { WORKED_DOCUMENT } from './fixtures'

function children(message: PageMessage, id: string): readonly string[] {
  const component = componentOf(message, id)
  return component === undefined ? [] : childrenOf(component)
}

function withComponents(components: readonly PageComponent[]): PageMessage {
  return { ...WORKED_DOCUMENT, createSurface: { ...WORKED_DOCUMENT.createSurface, components } }
}

const FROZEN_COPY = JSON.stringify(WORKED_DOCUMENT)

describe('reading a page message', () => {
  it('finds parts, parents, feeds and the tiles of a feed', () => {
    expect(parentOf(WORKED_DOCUMENT, 'orders_count')?.id).toBe('figures')
    expect(partsUnder(WORKED_DOCUMENT, 'figures')).toEqual(['figures', 'orders_count', 'tasks_chart'])
    expect(Object.keys(feedsOf(WORKED_DOCUMENT))).toEqual(['orders', 'tasks'])
    const orders = componentOf(WORKED_DOCUMENT, 'orders_count')
    expect(orders === undefined ? null : feedKeyOf(orders)).toBe('orders')
    expect(tilesOfFeed(WORKED_DOCUMENT, 'orders').map((tile) => tile.id)).toEqual(['orders_count', 'latest'])
    expect(hasToolFeed(WORKED_DOCUMENT)).toBe(true)
  })
})

describe('moving', () => {
  it('moves a part among its container parts', () => {
    const edited = moveUp(WORKED_DOCUMENT, 'tasks_chart')
    expect(edited.refused).toBeNull()
    expect(children(edited.message, 'figures')).toEqual(['tasks_chart', 'orders_count'])
    expect(children(moveDown(WORKED_DOCUMENT, 'title').message, 'root')).toEqual(['intro', 'title', 'figures', 'latest'])
  })

  it('refuses the first part up, the last down, and the root', () => {
    expect(moveUp(WORKED_DOCUMENT, 'title')).toEqual({ message: WORKED_DOCUMENT, refused: 'That part is already first.' })
    expect(moveDown(WORKED_DOCUMENT, 'latest').refused).toBe('That part is already last.')
    expect(moveUp(WORKED_DOCUMENT, 'root').refused).toBe('The dashboard itself cannot be moved.')
    expect(moveUp(WORKED_DOCUMENT, 'gone').refused).toBe('That part is not on this dashboard.')
  })
})

describe('removing', () => {
  it('removes a row with its tiles, and keeps a feed another tile still reads', () => {
    const edited = removePart(WORKED_DOCUMENT, 'figures')
    expect(children(edited.message, 'root')).toEqual(['title', 'intro', 'latest'])
    expect(componentOf(edited.message, 'orders_count')).toBeUndefined()
    expect(Object.keys(feedsOf(edited.message))).toEqual(['orders'])
  })

  it('keeps a row of two, and the root', () => {
    expect(removePart(WORKED_DOCUMENT, 'orders_count').refused).toBe(
      'A row holds two to four tiles, so this one stays. Remove the row instead.',
    )
    expect(removePart(WORKED_DOCUMENT, 'root').refused).toBe('The dashboard itself cannot be removed.')
  })

  it('keeps the last part of the dashboard', () => {
    const single = withComponents([
      { id: 'root', component: 'Stack', children: ['title'] },
      { id: 'title', component: 'Heading', text: 'Only' },
    ])
    expect(removePart(single, 'title').refused).toBe('A dashboard keeps at least one part.')
  })
})

describe('adding', () => {
  it('adds a heading and a paragraph at the end with ids of the server form', () => {
    const heading = addHeading(WORKED_DOCUMENT).message
    expect(children(heading, 'root').slice(-1)[0]).toBe('heading_1')
    expect(componentOf(heading, 'heading_1')).toEqual({ id: 'heading_1', component: 'Heading', text: 'New heading' })
    const paragraph = addParagraph(heading).message
    expect(children(paragraph, 'root').slice(-1)[0]).toBe('text_1')
  })

  it('adds a row of two to four, and refuses another size', () => {
    const row = addRow(WORKED_DOCUMENT, 3).message
    expect(children(row, 'row_1')).toEqual(['text_1', 'text_2', 'text_3'])
    expect(addRow(WORKED_DOCUMENT, 5).refused).toBe('A row holds two, three or four tiles.')
  })

  it('refuses a part past forty', () => {
    const many: PageComponent[] = Array.from({ length: 39 }, (_, index) => ({ id: `t${index}`, component: 'Text', text: 'x' }))
    const root: PageComponent = { id: 'root', component: 'Stack', children: many.slice(0, 20).map((part) => part.id) }
    expect(addHeading(withComponents([root, ...many])).refused).toBe('A dashboard can hold at most 40 parts.')
  })

  it('refuses a twenty-first part at the top', () => {
    const parts: PageComponent[] = Array.from({ length: 20 }, (_, index) => ({ id: `t${index}`, component: 'Text', text: 'x' }))
    const root: PageComponent = { id: 'root', component: 'Stack', children: parts.map((part) => part.id) }
    expect(addParagraph(withComponents([root, ...parts])).refused).toMatch(/at most 20/)
  })
})

describe("a bar chart's colours (12 Dec)", () => {
  const on = setColourEachBar(WORKED_DOCUMENT, 'tasks_chart', true).message

  it('writes colourEachBar on, and leaves it out when turned off, so off again matches the page before', () => {
    expect(componentOf(on, 'tasks_chart')?.colourEachBar).toBe(true)
    const off = setColourEachBar(on, 'tasks_chart', false)
    expect(off.refused).toBeNull()
    expect(componentOf(off.message, 'tasks_chart')).not.toHaveProperty('colourEachBar')
    expect(off.message).toEqual(WORKED_DOCUMENT)
  })

  it('keeps the setting when the kind changes away from bars and back', () => {
    const lines = setChartKind(on, 'tasks_chart', 'line').message
    expect(componentOf(lines, 'tasks_chart')?.colourEachBar).toBe(true)
    expect(componentOf(setChartKind(lines, 'tasks_chart', 'bar').message, 'tasks_chart')?.colourEachBar).toBe(true)
  })

  it('refuses a part that is not a chart, and leaves the page given untouched', () => {
    const frozen = JSON.stringify(WORKED_DOCUMENT)
    expect(setColourEachBar(WORKED_DOCUMENT, 'latest', true).refused).toBe(NOT_A_CHART_COLOURS)
    expect(JSON.stringify(WORKED_DOCUMENT)).toBe(frozen)
  })
})

describe("a part's settings", () => {
  it('sets a label, a chart kind, a table length, a direction and the words', () => {
    expect(componentOf(setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders').message, 'orders_count')?.label).toBe('Orders')
    expect(componentOf(setChartKind(WORKED_DOCUMENT, 'tasks_chart', 'line').message, 'tasks_chart')?.kind).toBe('line')
    expect(componentOf(setTableLimit(WORKED_DOCUMENT, 'latest', 25).message, 'latest')?.limit).toBe(25)
    expect(componentOf(setGoodDirection(WORKED_DOCUMENT, 'orders_count', 'up').message, 'orders_count')?.good).toBe('up')
    expect(componentOf(setText(WORKED_DOCUMENT, 'title', 'This week').message, 'title')?.text).toBe('This week')
  })

  it('refuses a setting the part does not have, and a value past its cap', () => {
    expect(setLabel(WORKED_DOCUMENT, 'title', 'x').refused).toBe('Only a figure, a chart, a table or a list has this setting.')
    expect(setLabel(WORKED_DOCUMENT, 'orders_count', 'x'.repeat(61)).refused).toBe('A label has 1 to 60 characters.')
    expect(setChartKind(WORKED_DOCUMENT, 'latest', 'bar').refused).toBe('Only a chart has a kind.')
    expect(setTableLimit(WORKED_DOCUMENT, 'latest', 51).refused).toBe('A table shows 1 to 50 rows.')
    expect(setGoodDirection(WORKED_DOCUMENT, 'tasks_chart', 'up').refused).toBe('Only a figure has a direction that is good.')
    expect(setText(WORKED_DOCUMENT, 'title', '').refused).toBe('A heading has 1 to 120 characters.')
  })
})

describe("a feed's refresh time", () => {
  it('sets it for a feed from a connected app', () => {
    const edited = setFeedEvery(WORKED_DOCUMENT, 'orders', 600)
    expect(feedsOf(edited.message).orders.every).toBe(600)
    expect(feedsOf(edited.message).tasks).toEqual(feedsOf(WORKED_DOCUMENT).tasks)
  })

  it('refuses another source, a time out of range and a feed the page does not declare', () => {
    expect(setFeedEvery(WORKED_DOCUMENT, 'tasks', 600).refused).toBe('Only a source from a connected app refreshes on a timer.')
    expect(setFeedEvery(WORKED_DOCUMENT, 'orders', 60).refused).toBe('A source refreshes between every 5 minutes and once a day.')
    expect(setFeedEvery(WORKED_DOCUMENT, 'none', 600).refused).toBe('That tile has no source of its own.')
  })
})

describe('the message given', () => {
  it('is never changed by any edit', () => {
    moveUp(WORKED_DOCUMENT, 'tasks_chart')
    removePart(WORKED_DOCUMENT, 'figures')
    addRow(WORKED_DOCUMENT, 2)
    setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders')
    setFeedEvery(WORKED_DOCUMENT, 'orders', 600)
    expect(JSON.stringify(WORKED_DOCUMENT)).toBe(FROZEN_COPY)
  })
})
