/**
 * PRD-300 US-230 to US-232 — the edits by hand Wave 2b adds, each pure: a section added with its title, retitled and
 * filled; a part moved into and out of a section by Move up and Move down; a section moved with everything in it,
 * never into another; a section removed with everything in it, and how many tiles go with it; a list's limit; a
 * target typed on the tile. Each refuses with a sentence where it cannot, and never touches the message given.
 */
import { describe, expect, it } from 'vitest'

import { childrenOf, componentOf, feedsOf } from '../document'
import { removePart, setListLimit, setTarget } from '../edit'
import {
  LIST_LIMIT_RANGE,
  NOT_A_LIST,
  NOT_A_PROGRESS,
  NOT_A_SECTION,
  SECTION_FULL,
  SECTION_KEEPS_ONE,
  SECTION_TITLE_LENGTH,
  TARGET_NOT_A_NUMBER,
} from '../labels'
import { addSection, addToSection, movePartDown, movePartUp, setSectionTitle, tilesIn } from '../section-edit'
import type { PageComponent, PageMessage } from '../types'
import { GROUPED_COMPONENTS, GROUPED_DOCUMENT, groupedWith } from './section-fixtures'

const FROZEN_COPY = JSON.stringify(GROUPED_DOCUMENT)

function children(message: PageMessage, id: string): readonly string[] {
  const component = componentOf(message, id)
  return component === undefined ? [] : childrenOf(component)
}

/** "This week" holding `count` paragraphs, and a paragraph below it on the dashboard. */
function fullWeek(count: number): PageMessage {
  const texts: PageComponent[] = Array.from({ length: count }, (_, index) => ({ id: `t_${index}`, component: 'Text', text: 'Words.' }))
  const kept = GROUPED_COMPONENTS.filter((component) => !['week', 'tasks_chart', 'root'].includes(component.id))
  return groupedWith([
    { id: 'root', component: 'Stack', children: ['title', 'orders', 'week', 'note'] },
    ...kept,
    { id: 'week', component: 'Section', title: 'This week', children: texts.map((text) => text.id) },
    ...texts,
  ])
}

describe('adding a section and changing it', () => {
  it('adds a section with its title at the end of the dashboard, holding one new paragraph', () => {
    const edited = addSection(GROUPED_DOCUMENT, 'Money')
    expect(edited.refused).toBeNull()
    const root = children(edited.message, 'root')
    const added = componentOf(edited.message, root[root.length - 1])
    expect(added).toMatchObject({ component: 'Section', title: 'Money' })
    const inside = children(edited.message, added?.id ?? '')
    expect(inside).toHaveLength(1)
    expect(componentOf(edited.message, inside[0])?.component).toBe('Text')
    expect(JSON.stringify(GROUPED_DOCUMENT)).toBe(FROZEN_COPY)
  })

  it('refuses a title that is empty, too long, only spaces or holds a control character', () => {
    for (const title of ['', '   ', 'x'.repeat(61), 'Bell\u0007']) {
      const edited = addSection(GROUPED_DOCUMENT, title)
      expect(edited.refused).toBe(SECTION_TITLE_LENGTH)
      expect(edited.message).toBe(GROUPED_DOCUMENT)
    }
    expect(addSection(GROUPED_DOCUMENT, '😀'.repeat(60)).refused).toBeNull()
  })

  it('changes a section’s title, and refuses a title on anything else', () => {
    expect(componentOf(setSectionTitle(GROUPED_DOCUMENT, 'week', 'Next week').message, 'week')?.title).toBe('Next week')
    expect(setSectionTitle(GROUPED_DOCUMENT, 'week', '').refused).toBe(SECTION_TITLE_LENGTH)
    expect(setSectionTitle(GROUPED_DOCUMENT, 'note', 'A title').refused).toBe(NOT_A_SECTION)
  })

  it('adds a heading, a paragraph or a row at the end of a section, and refuses past twenty parts', () => {
    const heading = addToSection(GROUPED_DOCUMENT, 'week', 'heading')
    const inside = children(heading.message, 'week')
    expect(inside[0]).toBe('tasks_chart')
    expect(componentOf(heading.message, inside[1])?.component).toBe('Heading')
    const row = addToSection(GROUPED_DOCUMENT, 'week', 3)
    const added = children(row.message, 'week')[1]
    expect(children(row.message, added)).toHaveLength(3)
    expect(addToSection(GROUPED_DOCUMENT, 'note', 'text').refused).toBe(NOT_A_SECTION)
    expect(addToSection(fullWeek(20), 'week', 'text').refused).toBe(SECTION_FULL)
  })
})

describe('moving into and out of a section', () => {
  it('moves the first part of a section up out of it, just above it', () => {
    const edited = movePartUp(GROUPED_DOCUMENT, 'figures')
    expect(children(edited.message, 'root')).toEqual(['title', 'figures', 'orders', 'note', 'week'])
    expect(children(edited.message, 'orders')).toEqual(['latest_list'])
  })

  it('moves the last part of a section down out of it, just below it', () => {
    const edited = movePartDown(GROUPED_DOCUMENT, 'latest_list')
    expect(children(edited.message, 'root')).toEqual(['title', 'orders', 'latest_list', 'note', 'week'])
    expect(children(edited.message, 'orders')).toEqual(['figures'])
  })

  it('moves a part up into the end of the section above it, and down into the start of the one below', () => {
    const up = movePartUp(GROUPED_DOCUMENT, 'note')
    expect(children(up.message, 'orders')).toEqual(['figures', 'latest_list', 'note'])
    expect(children(up.message, 'root')).toEqual(['title', 'orders', 'week'])
    const down = movePartDown(GROUPED_DOCUMENT, 'note')
    expect(children(down.message, 'week')).toEqual(['note', 'tasks_chart'])
    expect(JSON.stringify(GROUPED_DOCUMENT)).toBe(FROZEN_COPY)
  })

  it('moves a part among its neighbours inside a section', () => {
    expect(children(movePartDown(GROUPED_DOCUMENT, 'figures').message, 'orders')).toEqual(['latest_list', 'figures'])
  })

  it('refuses to take the last part out of a section, and to put a part into a full one', () => {
    expect(movePartUp(GROUPED_DOCUMENT, 'tasks_chart').refused).toBe(SECTION_KEEPS_ONE)
    expect(movePartDown(GROUPED_DOCUMENT, 'tasks_chart').refused).toBe(SECTION_KEEPS_ONE)
    expect(movePartUp(fullWeek(20), 'note').refused).toBe(SECTION_FULL)
  })

  it('moves a section with everything in it, past another section and never into it', () => {
    const once = movePartDown(GROUPED_DOCUMENT, 'orders')
    expect(children(once.message, 'root')).toEqual(['title', 'note', 'orders', 'week'])
    const twice = movePartDown(once.message, 'orders')
    expect(children(twice.message, 'root')).toEqual(['title', 'note', 'week', 'orders'])
    expect(children(twice.message, 'week')).toEqual(['tasks_chart'])
    expect(children(twice.message, 'orders')).toEqual(['figures', 'latest_list'])
    expect(children(twice.message, 'figures')).toEqual(['orders_count', 'month'])
    expect(twice.message.createSurface.components).toHaveLength(GROUPED_COMPONENTS.length)
  })
})

describe('removing a section', () => {
  it('counts the tiles in it, at any depth', () => {
    expect(tilesIn(GROUPED_DOCUMENT, 'orders')).toBe(3)
    expect(tilesIn(GROUPED_DOCUMENT, 'week')).toBe(1)
  })

  it('removes a section with everything in it, and the sources only its tiles read', () => {
    const edited = removePart(GROUPED_DOCUMENT, 'orders')
    expect(edited.refused).toBeNull()
    expect(children(edited.message, 'root')).toEqual(['title', 'note', 'week'])
    for (const id of ['orders', 'figures', 'orders_count', 'month', 'latest_list']) expect(componentOf(edited.message, id)).toBeUndefined()
    expect(Object.keys(feedsOf(edited.message))).toEqual(['tasks'])
  })

  it('refuses to remove the one part a section holds', () => {
    expect(removePart(GROUPED_DOCUMENT, 'tasks_chart').refused).toBe(SECTION_KEEPS_ONE)
  })
})

describe('a list’s limit and a target', () => {
  it('sets how many items a list shows, 1 to 50, and only on a list', () => {
    expect(componentOf(setListLimit(GROUPED_DOCUMENT, 'latest_list', 3).message, 'latest_list')?.limit).toBe(3)
    for (const limit of [0, 51, 2.5]) expect(setListLimit(GROUPED_DOCUMENT, 'latest_list', limit).refused).toBe(LIST_LIMIT_RANGE)
    expect(setListLimit(GROUPED_DOCUMENT, 'orders_count', 3).refused).toBe(NOT_A_LIST)
  })

  it('writes a typed target as the number itself, dropping the source only the old target read', () => {
    const edited = setTarget(GROUPED_DOCUMENT, 'month', 250)
    expect(edited.refused).toBeNull()
    expect(componentOf(edited.message, 'month')?.of).toBe(250)
    expect(Object.keys(feedsOf(edited.message))).toEqual(['orders', 'tasks'])
    expect(Object.keys(feedsOf(GROUPED_DOCUMENT))).toEqual(['orders', 'tasks', 'goal'])
  })

  it('refuses a target that is not a number, and a target on anything else', () => {
    for (const target of [Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(setTarget(GROUPED_DOCUMENT, 'month', target).refused).toBe(TARGET_NOT_A_NUMBER)
    }
    expect(setTarget(GROUPED_DOCUMENT, 'orders_count', 10).refused).toBe(NOT_A_PROGRESS)
  })
})
