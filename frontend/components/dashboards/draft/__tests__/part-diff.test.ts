/**
 * PRD-300, the "Tell Auto" bar (A3) — what one sentence did to a dashboard, read by comparing documents: the tiles it
 * changed, added and took out (containers never counted), the marks they are drawn with, and the leaving tiles drawn
 * back in their old places for the screen, with what they read, unless their place is gone, is a row, or is full.
 */
import { describe, expect, it } from 'vitest'

import { STACK_CHILDREN } from '@/lib/a2ui/limits'
import { WORKED_DOCUMENT, readMessage } from '@/lib/dashboards/__tests__/fixtures'
import { childrenOf, componentOf, feedsOf } from '@/lib/dashboards/document'
import { addHeading, setLabel, withComponents } from '@/lib/dashboards/edit'
import type { PageComponent, PageMessage } from '@/lib/dashboards/types'
import { isRecord } from '@/lib/described-pages/guards'

import {
  NO_DIFF,
  changingMarks,
  diffSize,
  keptMarks,
  mergeMarks,
  openMarks,
  partDiff,
  withLeaving,
} from '../part-diff'

const ROOT = 'root'

/** `message` with `id` taken out of its parent and the document. */
function without(message: PageMessage, id: string): PageMessage {
  const parts = message.createSurface.components
    .filter((part) => part.id !== id)
    .map((part): PageComponent => (childrenOf(part).includes(id) ? { ...part, children: childrenOf(part).filter((child) => child !== id) } : part))
  return withComponents(message, parts)
}

/** `message` with only the feeds named kept, in its definitions and its data. */
function withFeeds(message: PageMessage, keys: readonly string[]): PageMessage {
  const pick = (record: Readonly<Record<string, unknown>>) => Object.fromEntries(Object.entries(record).filter(([key]) => keys.includes(key)))
  const surface = message.createSurface
  const data = surface.dataModel?.feeds
  const feeds = isRecord(data) ? pick(data) : {}
  return {
    ...message,
    createSurface: {
      ...surface,
      metadata: { extensions: { app_automatos_feeds: pick(feedsOf(message)) } },
      dataModel: { feeds },
    },
  }
}

describe('what a sentence did', () => {
  it('reads a changed tile, an added part and a tile taken out', () => {
    const relabelled = setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders by week').message
    expect(partDiff(WORKED_DOCUMENT, relabelled)).toEqual({ changed: new Set(['orders_count']), added: new Set(), leaving: new Set() })

    const headed = addHeading(WORKED_DOCUMENT).message
    const added = partDiff(WORKED_DOCUMENT, headed)
    expect(added.changed.size).toBe(0)
    expect(added.added.size).toBe(1)
    expect([...added.added].every((id) => componentOf(WORKED_DOCUMENT, id) === undefined)).toBe(true)

    expect(partDiff(WORKED_DOCUMENT, without(WORKED_DOCUMENT, 'latest')).leaving).toEqual(new Set(['latest']))
  })

  it('never counts a container, and reads nothing without both documents', () => {
    const diff = partDiff(WORKED_DOCUMENT, without(WORKED_DOCUMENT, 'latest'))
    expect(diff.changed.has(ROOT)).toBe(false)
    expect(diffSize(diff)).toBe(1)
    expect(partDiff(null, WORKED_DOCUMENT)).toBe(NO_DIFF)
    expect(partDiff(WORKED_DOCUMENT, null)).toBe(NO_DIFF)
  })
})

describe('the marks', () => {
  const diff = { changed: new Set(['a']), added: new Set(['b']), leaving: new Set(['c']) }

  it('marks an open change changed, new and leaving, and kept changes kept', () => {
    expect([...openMarks(diff)]).toEqual([['a', 'changed'], ['b', 'new'], ['c', 'leaving']])
    expect([...keptMarks(diff)]).toEqual([['a', 'kept'], ['b', 'kept_new']])
    expect([...changingMarks(['a'])]).toEqual([['a', 'changing']])
  })

  it('draws the first marks over the second', () => {
    const merged = mergeMarks(changingMarks(['a']), keptMarks(diff))
    expect(merged.get('a')).toBe('changing')
    expect(merged.get('b')).toBe('kept_new')
  })
})

describe('the leaving tiles drawn back', () => {
  it('puts a leaving tile back in its old place, with the feed it reads and its figures', () => {
    const after = withFeeds(without(readMessage(7), 'latest'), ['tasks'])
    const drawn = withLeaving(after, WORKED_DOCUMENT, new Set(['latest']), readMessage(42))
    const root = componentOf(drawn, ROOT)
    expect(root === undefined ? [] : childrenOf(root)).toEqual(['title', 'intro', 'figures', 'latest'])
    expect(componentOf(drawn, 'latest')).toEqual(componentOf(WORKED_DOCUMENT, 'latest'))
    expect(feedsOf(drawn)).toHaveProperty('orders')
    const figures = readMessage(42).createSurface.dataModel?.feeds
    expect(drawn.createSurface.dataModel?.feeds).toHaveProperty('orders', isRecord(figures) ? figures.orders : undefined)
    expect(isRecord(figures) && figures.orders !== undefined).toBe(true)
    expect(componentOf(after, 'latest')).toBeUndefined()
  })

  it('draws nothing back into a row, a place that went too, or a full place', () => {
    const fromRow = without(WORKED_DOCUMENT, 'orders_count')
    expect(withLeaving(fromRow, WORKED_DOCUMENT, new Set(['orders_count']), null)).toBe(fromRow)

    const grouped = withComponents(WORKED_DOCUMENT, [
      ...WORKED_DOCUMENT.createSurface.components.map((part) => (part.id === ROOT ? { ...part, children: ['title', 'intro', 'figures', 'group'] } : part)),
      { id: 'group', component: 'Stack', children: ['latest'] },
    ])
    const placeGone = without(without(grouped, 'latest'), 'group')
    expect(withLeaving(placeGone, grouped, new Set(['latest']), null)).toBe(placeGone)

    const fillers = Array.from({ length: STACK_CHILDREN.max }, (_, index) => `filler_${index}`)
    const full = withComponents(
      WORKED_DOCUMENT,
      without(WORKED_DOCUMENT, 'latest').createSurface.components.map((part) => (part.id === ROOT ? { ...part, children: fillers } : part)),
    )
    expect(withLeaving(full, WORKED_DOCUMENT, new Set(['latest']), null)).toBe(full)
  })

  it('changes nothing when nothing leaves', () => {
    expect(withLeaving(WORKED_DOCUMENT, WORKED_DOCUMENT, new Set(), null)).toBe(WORKED_DOCUMENT)
  })
})
