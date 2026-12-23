/**
 * PRD-300 US-215, D24 — what the editor reads from a dashboard: a part's name on its controls, where Move up and Move
 * down would move it, the source a tile shares,
 * and when the shown version's figures answer a document changed by hand (so the draft route is not asked).
 */
import { describe, expect, it } from 'vitest'

import { WORKED_DOCUMENT, WORKED_FEEDS, dataMessage } from '@/lib/dashboards/__tests__/fixtures'
import { GROUPED_DOCUMENT } from '@/lib/dashboards/__tests__/section-fixtures'
import { componentOf } from '@/lib/dashboards/document'
import { moveDown, setFeedEvery, setLabel } from '@/lib/dashboards/edit'
import type { PageMessage } from '@/lib/dashboards/types'

import { figuresFor, moveChoices, partName, sameDocument, sharedSource } from '../editor-model'

function part(message: PageMessage, id: string) {
  const found = componentOf(message, id)
  if (found === undefined) throw new Error(`no part ${id}`)
  return found
}

describe('partName', () => {
  it('names a part by its label, title or words, shortened, else by what it is', () => {
    const names = WORKED_DOCUMENT.createSurface.components.map((component) => [component.id, partName(component)])
    expect(names).toEqual([
      ['root', 'The dashboard'],
      ['title', 'Orders and tasks this week'],
      ['intro', "Orders come from the shop's connected app every hour. Tasks …"],
      ['figures', 'A row'],
      ['orders_count', 'Orders since Monday'],
      ['tasks_chart', 'Tasks by status'],
      ['latest', 'Latest orders'],
    ])
    expect(partName(part(GROUPED_DOCUMENT, 'orders'))).toBe('Orders')
  })
})

describe('moveChoices', () => {
  it('offers Move up and Move down only where there is a place to move to, among the part’s own neighbours', () => {
    const moves = Object.fromEntries(
      ['title', 'intro', 'figures', 'orders_count', 'tasks_chart', 'latest'].map((id) => {
        const choices = moveChoices(WORKED_DOCUMENT, id)
        return [id, [choices.up, choices.down]]
      }),
    )
    expect(moves).toEqual({
      title: [false, true],
      intro: [true, true],
      figures: [true, true],
      orders_count: [false, true],
      tasks_chart: [true, false],
      latest: [true, false],
    })
  })

  it('offers Move up and Move down into and out of a section, but not out of one that would be left empty', () => {
    const moves = (id: string) => {
      const choices = moveChoices(GROUPED_DOCUMENT, id)
      return [choices.up, choices.down]
    }
    expect(moves('figures')).toEqual([true, true])
    expect(moves('latest_list')).toEqual([true, true])
    expect(moves('note')).toEqual([true, true])
    expect(moves('tasks_chart')).toEqual([false, false])
    expect(moves('week')).toEqual([true, false])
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
