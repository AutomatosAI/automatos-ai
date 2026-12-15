/**
 * PRD-300 (the lead's ruling 3) — when a dashboard tile in the chat reads its figures, in one function: a card of core
 * or module reads reads when it comes into view, at any age; a card that reads a connected app or a telemetry
 * datasource reads on view only within 24 hours of the reply, and after that on a press. A read is kept 5 minutes.
 */
import { describe, expect, it } from 'vitest'

import { APP_CARD_READS_ON_VIEW_MS, CARD_FIGURES_STALE_MS, repliedAtOf, whenCardReads } from '../card-reads'
import { APP_CARD, BOARD_CARD, LIVE_CARD } from './card-fixtures'

const NOW = Date.parse('2026-12-13T12:00:00Z')
const HOUR = 60 * 60_000
const ago = (ms: number) => new Date(NOW - ms).toISOString()

describe('when a card reads its figures', () => {
  it('names its bounds: a day for a connected app, five minutes kept', () => {
    expect(APP_CARD_READS_ON_VIEW_MS).toBe(24 * HOUR)
    expect(CARD_FIGURES_STALE_MS).toBe(5 * 60_000)
  })

  it('a card of core reads reads on view, however old the reply', () => {
    expect(whenCardReads(BOARD_CARD.document, ago(1000 * HOUR), NOW)).toBe('on_view')
    expect(whenCardReads(BOARD_CARD.document, undefined, NOW)).toBe('on_view')
  })

  it('a card that reads a connected app reads on view within a day of the reply, and on a press after it', () => {
    expect(whenCardReads(APP_CARD.document, ago(HOUR), NOW)).toBe('on_view')
    expect(whenCardReads(APP_CARD.document, ago(24 * HOUR), NOW)).toBe('on_view')
    expect(whenCardReads(APP_CARD.document, ago(24 * HOUR + 1), NOW)).toBe('on_press')
  })

  it('a card that reads a telemetry datasource follows the same rule: each read is a trial outside core', () => {
    expect(whenCardReads(LIVE_CARD.document, ago(HOUR), NOW)).toBe('on_view')
    expect(whenCardReads(LIVE_CARD.document, ago(24 * HOUR), NOW)).toBe('on_view')
    expect(whenCardReads(LIVE_CARD.document, ago(24 * HOUR + 1), NOW)).toBe('on_press')
    expect(whenCardReads(LIVE_CARD.document, undefined, NOW)).toBe('on_view')
    expect(whenCardReads(LIVE_CARD.document, 'yesterday', NOW)).toBe('on_press')
  })

  it('a reply still streamed (no time) is fresh; a time that cannot be read is treated as old', () => {
    expect(whenCardReads(APP_CARD.document, undefined, NOW)).toBe('on_view')
    expect(whenCardReads(APP_CARD.document, 'yesterday', NOW)).toBe('on_press')
  })

  it("reads a message's time only when it is text", () => {
    expect(repliedAtOf({ createdAt: '2026-12-13T10:00:00Z' })).toBe('2026-12-13T10:00:00Z')
    expect(repliedAtOf({ createdAt: new Date(NOW) })).toBeUndefined()
    expect(repliedAtOf({})).toBeUndefined()
    expect(repliedAtOf(null)).toBeUndefined()
  })
})
