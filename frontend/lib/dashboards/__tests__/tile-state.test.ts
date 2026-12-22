/**
 * PRD-300 US-209 — every tile state of the design brief's Part 1, for a manager and for anyone else, in both forms
 * where the state has two (figures kept on screen, or the line alone).
 */
import { describe, expect, it } from 'vitest'

import { tileStateOf, type TileViewer } from '../tile-state'
import type { FeedState } from '../types'
import { orderState } from './fixtures'

const NOW = new Date('2026-12-10T15:00:00Z')
const WRITING = { locale: 'en-GB', timeZone: 'UTC' }
const MANAGER: TileViewer = { manager: true, now: NOW, writing: WRITING }
const MEMBER: TileViewer = { manager: false, now: NOW, writing: WRITING }
const FETCHED = '2026-12-07T15:00:00Z'
const NO_DATA: Partial<FeedState> = { data: null, fetched_at: null }

function state(overrides: Partial<FeedState>): FeedState {
  return orderState(42, { fetched_at: FETCHED, ...overrides })
}

describe('working, waiting and nothing to show', () => {
  it('draws the figures with no line', () => {
    expect(tileStateOf(state({}), MEMBER)).toEqual({
      kind: 'working', showsFigures: true, line: null, since: null, action: null, askWords: null,
    })
  })

  it('waits for the first figures while pending, and while the feed has no state', () => {
    expect(tileStateOf(state({ status: 'pending', ...NO_DATA }), MANAGER).line).toBe('Waiting for the first figures.')
    expect(tileStateOf(undefined, MANAGER).kind).toBe('waiting')
  })

  it('says nothing to show for an empty answer, in the server sentence where it gave one', () => {
    expect(tileStateOf(state({ data: { rows: [], total: 0 } }), MEMBER)).toMatchObject({
      kind: 'nothing', showsFigures: false, line: 'There is nothing to show yet.',
    })
    expect(tileStateOf(state({ data: { value: null }, error: 'No orders yet today.' }), MEMBER).line).toBe(
      'No orders yet today.',
    )
  })
})

describe('part of the answer', () => {
  it('keeps the figure and names the app', () => {
    expect(tileStateOf(state({ status: 'partial' }), MEMBER)).toMatchObject({
      kind: 'partial', showsFigures: true,
      line: 'This may not be everything: Shop returned the first part only.',
    })
  })

  it('says the server’s reason when it gave one: rows not counted, rows in the future, a first page', () => {
    const reason = '3 rows not counted: their figure is not a number.'
    expect(tileStateOf(state({ status: 'partial', error: reason }), MEMBER)).toMatchObject({
      kind: 'partial', showsFigures: true, line: reason,
    })
  })
})

describe('out of date', () => {
  it('says when it last refreshed; a manager gets Refresh', () => {
    const stale = tileStateOf(state({ status: 'stale' }), MANAGER)
    expect(stale).toMatchObject({ kind: 'stale', showsFigures: true, line: 'Last refreshed 3 days ago', since: null })
    expect(stale.action).toEqual({ kind: 'refresh', label: 'Refresh' })
    expect(tileStateOf(state({ status: 'stale' }), MEMBER).action).toBeNull()
  })

  it('shows the line alone when it never had figures', () => {
    expect(tileStateOf(state({ status: 'stale', data: null }), MEMBER).showsFigures).toBe(false)
  })
})

describe('failed', () => {
  const failed = { status: 'failed' as const, error: 'The shop refused the request.', tried_at: '2026-12-10T14:02:00Z' }

  it('keeps the figures, with the server sentence and when it was tried; a manager gets Open Tools', () => {
    const tile = tileStateOf(state(failed), MANAGER)
    expect(tile).toMatchObject({
      kind: 'failed', showsFigures: true,
      line: 'The shop refused the request. Last tried today at 14:02.',
      since: 'Last refreshed 3 days ago',
    })
    expect(tile.action).toEqual({ kind: 'open_tools', label: 'Open Tools' })
  })

  it('shows the line alone when it never had figures, and no action for anyone else', () => {
    const tile = tileStateOf(state({ ...failed, ...NO_DATA }), MEMBER)
    expect(tile).toMatchObject({ showsFigures: false, since: null, action: null, askWords: null })
  })
})

describe('app not connected', () => {
  const notConnected = { status: 'not_connected' as const }

  it('offers a manager to connect the app', () => {
    const tile = tileStateOf(state(notConnected), MANAGER)
    expect(tile).toMatchObject({ kind: 'not_connected', line: 'Connect Shop to see this.', showsFigures: true })
    expect(tile.action).toEqual({ kind: 'connect', app: 'Shop', label: 'Connect Shop' })
    expect(tile.askWords).toBeNull()
  })

  it('tells anyone else to ask, with the line alone when it never had figures', () => {
    const tile = tileStateOf(state({ ...notConnected, ...NO_DATA }), MEMBER)
    expect(tile).toMatchObject({ showsFigures: false, action: null, askWords: 'Ask an owner or admin to connect Shop' })
  })
})

describe('not available here and not yours', () => {
  it('says the install does not show it, or the server sentence', () => {
    expect(tileStateOf(state({ status: 'unavailable', error: null }), MEMBER).line).toBe(
      'This install does not show figures from connected apps.',
    )
    const paused = tileStateOf(state({ status: 'unavailable', error: 'Background work is paused for this workspace.' }), MANAGER)
    expect(paused).toMatchObject({ line: 'Background work is paused for this workspace.', showsFigures: true, action: null })
  })

  it('never draws figures a person may not see', () => {
    expect(tileStateOf(state({ status: 'not_yours', error: null }), MEMBER)).toMatchObject({
      kind: 'not_yours', showsFigures: false, line: 'You cannot see this figure. Ask an owner or admin.',
    })
  })
})
