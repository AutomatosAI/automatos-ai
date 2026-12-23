/**
 * PRD-300 US-210 — a tile's source line, `App · What it asks · when`, in the words of the design's renderer table,
 * for each state of a source from a connected app, and "live" for Automatos and a module's records.
 */
import { describe, expect, it } from 'vitest'

import { timeAt } from '@/lib/dashboards/format'
import { LIVE, UNCHECKED_SOURCE } from '@/lib/dashboards/labels'
import type { FeedState } from '@/lib/dashboards/types'
import { sourceLineOf, sourceWhat } from '../source-line'

const NOW = new Date('2026-12-10T12:00:00Z')
const GB = { locale: 'en-GB', timeZone: 'UTC' }

function shop(overrides: Partial<FeedState>): FeedState {
  return {
    status: 'ok',
    source: { kind: 'tool', app: 'Shop', name: 'List orders' },
    fetched_at: '2026-12-10T11:58:00Z',
    every: 3600,
    error: null,
    data: { value: 1 },
    took_ms: 800,
    tried_at: '2026-12-10T11:58:00Z',
    describe: { asks: [], shows: 'How many.' },
    ...overrides,
  }
}

describe('sourceLineOf', () => {
  it('says a source that no longer passes its check is not allowed, never that it is live', () => {
    const refused = shop({ status: 'failed', source: { kind: 'unchecked' }, fetched_at: null, every: null, tried_at: null })
    expect(sourceLineOf(refused, NOW, GB)).toBe(UNCHECKED_SOURCE)
    expect(sourceLineOf(refused, NOW, GB)).not.toContain(LIVE)
    expect(sourceWhat({ kind: 'unchecked' })).toBe(UNCHECKED_SOURCE)
  })

  it('says when a working or partial source refreshed', () => {
    expect(sourceLineOf(shop({}), NOW, GB)).toBe('Shop · List orders · refreshed 2 min ago')
    expect(sourceLineOf(shop({ status: 'partial' }), NOW, GB)).toBe('Shop · List orders · refreshed 2 min ago')
  })

  it('says how often a source that has not run yet will refresh', () => {
    expect(sourceLineOf(shop({ status: 'pending', fetched_at: null, tried_at: null }), NOW, GB)).toBe(
      'Shop · List orders · refreshes hourly',
    )
  })

  it('says when an out-of-date source last refreshed', () => {
    expect(sourceLineOf(shop({ status: 'stale', fetched_at: '2026-12-07T12:00:00Z' }), NOW, GB)).toBe(
      'Shop · List orders · last refreshed 3 days ago',
    )
  })

  it('says when a failed source was last tried', () => {
    const tried = '2026-12-10T11:40:00Z'
    expect(sourceLineOf(shop({ status: 'failed', tried_at: tried }), NOW, GB)).toBe(
      `Shop · List orders · last tried ${timeAt(tried, NOW, GB)}`,
    )
  })

  it('says an app is not connected, without what it asks, and that an unavailable source is not refreshing', () => {
    expect(sourceLineOf(shop({ status: 'not_connected' }), NOW, GB)).toBe('Shop · not connected')
    expect(sourceLineOf(shop({ status: 'unavailable' }), NOW, GB)).toBe('Shop · List orders · not refreshing')
  })

  it('says live for Automatos and for a module, whatever their state', () => {
    const board = shop({ source: { kind: 'automatos', read: 'board.stats', name: 'Board' }, fetched_at: null })
    expect(sourceLineOf(board, NOW, GB)).toBe('Automatos · Board · live')
    expect(sourceLineOf({ ...board, status: 'not_yours' }, NOW, GB)).toBe('Automatos · Board · live')
    const records = shop({ source: { kind: 'module', module: 'stock', name: 'Batches' } })
    expect(sourceLineOf(records, NOW, GB)).toBe('stock · Batches · live')
  })

  it('names the source and what it asks for the sheet', () => {
    expect(sourceWhat({ kind: 'tool', app: 'Shop', name: 'List orders' })).toBe('Shop · List orders')
  })
})
