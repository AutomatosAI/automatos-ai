/**
 * PRD-300 US-212 — the rules of Refresh: a minute after an answer, the seconds a refusal gives, and "Refreshing" on the
 * tiles until figures newer than the ask are read, or two ticks at most.
 */
import { describe, expect, it } from 'vitest'

import {
  REFRESH_AGAIN_SECONDS,
  askedAt,
  lockAfterAnswer,
  lockAfterRefusal,
  secondsLeft,
  stillRefreshing,
} from '../refresh-lock'

const AT = Date.parse('2026-12-11T12:00:00Z')
const SECOND = 1000

describe('the lock on Refresh', () => {
  it('holds for a minute after an answer, counting down in whole seconds', () => {
    const lock = lockAfterAnswer(AT)
    expect(lock.done).toBe(true)
    expect(secondsLeft(lock.until, AT)).toBe(REFRESH_AGAIN_SECONDS)
    expect(secondsLeft(lock.until, AT + 59_500)).toBe(1)
    expect(secondsLeft(lock.until, AT + 61 * SECOND)).toBe(0)
  })

  it('holds for the seconds a refusal gives', () => {
    const lock = lockAfterRefusal(AT, 42)
    expect(lock.done).toBe(false)
    expect(secondsLeft(lock.until, AT)).toBe(42)
  })
})

describe('Refreshing on the tiles', () => {
  const asked = askedAt(AT, 60)

  it('reads the figures again a little after the next tick', () => {
    expect(asked.readAt).toBe(AT + 65 * SECOND)
  })

  it('lasts while the figures read are older than the ask', () => {
    expect(stillRefreshing(asked, '2026-12-11T11:58:00Z', AT + 10 * SECOND)).toBe(true)
    expect(stillRefreshing(asked, null, AT + 10 * SECOND)).toBe(true)
  })

  it('ends when newer figures arrive', () => {
    expect(stillRefreshing(asked, '2026-12-11T12:01:00Z', AT + 70 * SECOND)).toBe(false)
  })

  it('ends after two ticks even when no newer figures came, and never starts without an ask', () => {
    expect(stillRefreshing(asked, '2026-12-11T11:58:00Z', AT + 125 * SECOND)).toBe(false)
    expect(stillRefreshing(null, null, AT)).toBe(false)
  })
})
