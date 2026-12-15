/**
 * PRD-300 (owner's decision of 13 Dec 2026) — a tile from the chat added to a dashboard's document, purely: at the end,
 * with a width when it has none, under a free id and a free feed key (its bindings following), reading a feed already
 * there when its definition is the same (thresholds count: two thresholds are two feeds), within the caps (12 feeds, 20
 * parts at the top, 40 parts), and never touching what it was given. A telemetry tile keeps its `series/0/points`
 * binding and its feed's thresholds. Blank thresholds (`null`, none, levels all null) are none, and a null level is
 * one left out, so they never make a second copy of the same feed.
 */
import { describe, expect, it } from 'vitest'

import { COMPONENTS_MAX, FEEDS_MAX, STACK_CHILDREN } from '@/lib/a2ui/limits'

import { addCardTo, cardAsNewDraft, freeName, sameFeed } from '../card-merge'
import { componentOf, feedsOf } from '../document'
import { NO_ROOM_AT_TOP, TOO_MANY_PARTS } from '../labels'
import { NOT_A_CARD, TOO_MANY_FEEDS } from '../labels-chat-card'
import type { PageComponent, PageMessage } from '../types'
import { APP_CARD, APP_FEED, APP_TILE, BOARD_CARD, BOARD_FEED, BOARD_TILE, LIVE_CARD, LIVE_FEED, LIVE_TILE } from './card-fixtures'
import { CATALOG_ID, SURFACE_ID, WORKED_DOCUMENT, WORKED_FEEDS } from './fixtures'

function pageOf(components: readonly PageComponent[], feeds: Record<string, unknown> = {}): PageMessage {
  return {
    version: '1.0',
    createSurface: { surfaceId: SURFACE_ID, catalogId: CATALOG_ID, components, metadata: { extensions: { app_automatos_feeds: feeds } } },
  }
}

const texts = (count: number, from = 0): PageComponent[] =>
  Array.from({ length: count }, (_, index) => ({ id: `text_${from + index}`, component: 'Text', text: 'Words' }))

function rootChildren(message: PageMessage): readonly unknown[] {
  return componentOf(message, 'root')?.children as readonly unknown[]
}

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    Object.values(value as Record<string, unknown>).forEach(deepFreeze)
    Object.freeze(value)
  }
  return value
}

describe('a tile from the chat added to a dashboard', () => {
  it('goes at the end, with its own id and its feed under its own key, and a third of the width for a figure', () => {
    const added = addCardTo(WORKED_DOCUMENT, APP_CARD.document)
    expect(added.refused).toBeNull()
    expect(rootChildren(added.message)).toEqual([...rootChildren(WORKED_DOCUMENT), APP_TILE])
    expect(componentOf(added.message, APP_TILE)).toMatchObject({
      component: 'Stat', width: 'third', feed: APP_TILE, value: { '@path': `/feeds/${APP_TILE}/data/value` },
    })
    expect(feedsOf(added.message)).toEqual({ ...WORKED_FEEDS, [APP_TILE]: APP_FEED })
    expect(added.message.createSurface.surfaceId).toBe(SURFACE_ID)
  })

  it('reads a feed already on the dashboard with the same source and shape, whatever its refresh time or key order', () => {
    const { source, shape } = BOARD_FEED
    const base = pageOf([{ id: 'root', component: 'Stack', children: ['intro'] }, { id: 'intro', component: 'Text', text: 'Hi' }],
      { board: { shape, source, every: 900 } })
    const added = addCardTo(base, BOARD_CARD.document)
    expect(added.refused).toBeNull()
    expect(Object.keys(feedsOf(added.message))).toEqual(['board'])
    expect(componentOf(added.message, BOARD_TILE)).toMatchObject({
      component: 'Chart', width: 'half', feed: 'board',
      series: [{ label: 'Tasks by status', points: { '@path': '/feeds/board/data/points' } }],
    })
    expect(sameFeed({ source, shape, every: 300 }, { shape, source })).toBe(true)
    expect(sameFeed(BOARD_FEED, APP_FEED)).toBe(false)
  })

  it('takes a free id and a free feed key when its own are taken, and its bindings follow the key', () => {
    const base = pageOf(
      [{ id: 'root', component: 'Stack', children: [APP_TILE] }, { id: APP_TILE, component: 'Text', text: 'Taken' }],
      { [APP_TILE]: BOARD_FEED },
    )
    const added = addCardTo(base, APP_CARD.document)
    const next = `${APP_TILE}_1`
    expect(rootChildren(added.message)).toEqual([APP_TILE, next])
    expect(componentOf(added.message, next)).toMatchObject({ feed: next, value: { '@path': `/feeds/${next}/data/value` } })
    expect(feedsOf(added.message)).toEqual({ [APP_TILE]: BOARD_FEED, [next]: APP_FEED })
    expect(JSON.stringify(componentOf(added.message, next))).not.toContain(`/feeds/${APP_TILE}/`)
  })

  it('keeps a telemetry tile bound to its first series and its feed with its thresholds', () => {
    const added = addCardTo(WORKED_DOCUMENT, LIVE_CARD.document)
    expect(added.refused).toBeNull()
    expect(componentOf(added.message, LIVE_TILE)).toMatchObject({
      component: 'Chart', width: 'half', feed: LIVE_TILE,
      series: [{ label: 'Requests a second', points: { '@path': `/feeds/${LIVE_TILE}/data/series/0/points` } }],
    })
    expect(feedsOf(added.message)[LIVE_TILE]).toEqual(LIVE_FEED)
  })

  it('moves a telemetry binding under a free key with its series path kept', () => {
    const base = pageOf(
      [{ id: 'root', component: 'Stack', children: ['intro'] }, { id: 'intro', component: 'Text', text: 'Hi' }],
      { [LIVE_TILE]: BOARD_FEED },
    )
    const next = `${LIVE_TILE}_1`
    const added = addCardTo(base, LIVE_CARD.document)
    expect(componentOf(added.message, LIVE_TILE)).toMatchObject({
      feed: next, series: [{ points: { '@path': `/feeds/${next}/data/series/0/points` } }],
    })
    expect(feedsOf(added.message)[next]).toEqual(LIVE_FEED)
  })

  it('reads a telemetry feed already there only when its thresholds are the same', () => {
    const { thresholds, ...bare } = LIVE_FEED
    const other = { ...LIVE_FEED, thresholds: { ...thresholds, critical: 90 } }
    expect(sameFeed(LIVE_FEED, { ...LIVE_FEED, every: 300 })).toBe(true)
    expect(sameFeed(LIVE_FEED, other)).toBe(false)
    expect(sameFeed(LIVE_FEED, bare)).toBe(false)
    expect(sameFeed(bare, { ...bare })).toBe(true)
    const base = pageOf([{ id: 'root', component: 'Stack', children: ['intro'] }, { id: 'intro', component: 'Text', text: 'Hi' }],
      { live: other })
    const added = addCardTo(base, LIVE_CARD.document)
    expect(Object.keys(feedsOf(added.message))).toEqual(['live', LIVE_TILE])
    expect(componentOf(added.message, LIVE_TILE)?.feed).toBe(LIVE_TILE)
  })

  it('counts blank thresholds as none, and a null level as one left out', () => {
    const { thresholds, ...bare } = LIVE_FEED
    for (const blank of [null, {}, { warn: null }, { warn: null, critical: null }, { critical: undefined }]) {
      expect(sameFeed(bare, { ...bare, thresholds: blank })).toBe(true)
      expect(sameFeed({ ...bare, thresholds: null }, { ...bare, thresholds: blank })).toBe(true)
    }
    expect(sameFeed({ ...bare, thresholds: { warn: 50, critical: null } }, { ...bare, thresholds: { warn: 50 } })).toBe(true)
    expect(sameFeed({ ...bare, thresholds: { warn: 50, critical: null } }, { ...bare, thresholds: { warn: 60 } })).toBe(false)
    expect(sameFeed({ ...bare, thresholds: { warn: null } }, LIVE_FEED)).toBe(false)
    expect(sameFeed(bare, { ...bare, thresholds: { warn: 0 } })).toBe(false)
    expect(sameFeed({ ...bare, thresholds: null }, { ...bare, thresholds: { warn: 0, critical: null } })).toBe(false)
    expect(sameFeed({ ...bare, thresholds: { warn: 0 } }, { ...bare, thresholds: { warn: 0, critical: null } })).toBe(true)
    expect(sameFeed({ ...bare, thresholds: { ...thresholds, critical: null } }, { ...bare, thresholds: { warn: thresholds.warn } })).toBe(true)
  })

  it('reads a telemetry feed already there whose thresholds are null when the card has none', () => {
    const bare = { source: LIVE_FEED.source, shape: LIVE_FEED.shape, every: LIVE_FEED.every }
    const blankCard = pageOf(LIVE_CARD.document.createSurface.components, { [LIVE_TILE]: { ...bare, thresholds: { warn: null } } })
    const base = pageOf([{ id: 'root', component: 'Stack', children: ['intro'] }, { id: 'intro', component: 'Text', text: 'Hi' }],
      { live: { ...bare, thresholds: null } })
    const added = addCardTo(base, blankCard)
    expect(added.refused).toBeNull()
    expect(Object.keys(feedsOf(added.message))).toEqual(['live'])
    expect(componentOf(added.message, LIVE_TILE)?.feed).toBe('live')
  })

  it('keeps a width the tile already has', () => {
    const [root, tile] = APP_CARD.document.createSurface.components
    const wide = pageOf([root, { ...tile, width: 'full' }], { [APP_TILE]: APP_FEED })
    expect(componentOf(addCardTo(WORKED_DOCUMENT, wide).message, APP_TILE)?.width).toBe('full')
  })

  it('cuts a free name to 32 characters', () => {
    const long = 'a'.repeat(32)
    expect(freeName(new Set([long]), long)).toBe(`${'a'.repeat(30)}_1`)
    expect(freeName(new Set([long, `${'a'.repeat(30)}_1`]), long)).toBe(`${'a'.repeat(30)}_2`)
    expect(freeName(new Set(['other']), 'tile')).toBe('tile')
  })

  it(`refuses a new feed past ${FEEDS_MAX}, but reads one already there`, () => {
    const other = (index: number) => ({ source: { kind: 'automatos', read: 'board.stats', params: { period: `${index + 1}d` } }, shape: BOARD_FEED.shape })
    const feeds = Object.fromEntries(Array.from({ length: FEEDS_MAX }, (_, index) => [`feed_${index}`, other(index)]))
    const components = [{ id: 'root', component: 'Stack', children: ['text_0'] }, ...texts(1)]
    const base = pageOf(components, feeds)
    expect(addCardTo(base, APP_CARD.document)).toEqual({ message: base, refused: TOO_MANY_FEEDS })
    const holding = pageOf(components, { ...feeds, feed_0: { ...APP_FEED, every: 60 } })
    const added = addCardTo(holding, APP_CARD.document)
    expect(added.refused).toBeNull()
    expect(componentOf(added.message, APP_TILE)?.feed).toBe('feed_0')
    expect(Object.keys(feedsOf(added.message))).toHaveLength(FEEDS_MAX)
  })

  it('refuses when the top of the dashboard is full, or the dashboard holds all its parts', () => {
    const full = pageOf([{ id: 'root', component: 'Stack', children: texts(STACK_CHILDREN.max).map((t) => t.id) }, ...texts(STACK_CHILDREN.max)])
    expect(addCardTo(full, APP_CARD.document)).toEqual({ message: full, refused: NO_ROOM_AT_TOP })
    const section = { id: 'part', component: 'Section', title: 'All', children: texts(COMPONENTS_MAX - 2).map((t) => t.id) }
    const most = pageOf([{ id: 'root', component: 'Stack', children: ['part'] }, section, ...texts(COMPONENTS_MAX - 2)])
    expect(addCardTo(most, APP_CARD.document)).toEqual({ message: most, refused: TOO_MANY_PARTS })
  })

  it('refuses a card that holds no tile', () => {
    const empty = pageOf([{ id: 'root', component: 'Stack', children: ['words'] }, { id: 'words', component: 'Text', text: 'x' }])
    expect(addCardTo(WORKED_DOCUMENT, empty)).toEqual({ message: WORKED_DOCUMENT, refused: NOT_A_CARD })
  })

  it('changes nothing it was given', () => {
    const base = deepFreeze(structuredClone(WORKED_DOCUMENT))
    const card = deepFreeze(structuredClone(APP_CARD.document))
    const before = JSON.stringify([base, card])
    expect(() => addCardTo(base, card)).not.toThrow()
    expect(JSON.stringify([base, card])).toBe(before)
  })
})

describe('a tile from the chat as a new dashboard', () => {
  it("is the card's document as a new draft, with its title and the person's sentence", () => {
    expect(cardAsNewDraft(BOARD_CARD)).toEqual({
      title: BOARD_CARD.title, described_as: BOARD_CARD.describedAs, document: BOARD_CARD.document, dashboard_id: null,
    })
  })
})

describe('the refusals', () => {
  it('say the feed cap in words', () => {
    expect(TOO_MANY_FEEDS).toContain(String(FEEDS_MAX))
  })
})
