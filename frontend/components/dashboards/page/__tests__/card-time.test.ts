/**
 * PRD-300 US-211 — the time at the foot of a card: "Changed today at 14:02" on the day itself, "Changed 9 Dec"
 * before it, and "Saved by <name> …" for a dashboard never shown yet. Written in a fixed language and time zone.
 */
import { describe, expect, it } from 'vitest'

import { RECORD } from '@/lib/dashboards/__tests__/fixtures'
import type { DashboardListItem } from '@/lib/dashboards/types'

import { cardTime, whenWords } from '../card-time'

const OPTIONS = { locale: 'en-GB', timeZone: 'UTC' }
const NOW = new Date('2026-12-11T16:30:00Z')

function item(overrides: Partial<DashboardListItem>): DashboardListItem {
  return { ...RECORD, shown: true, waiting: false, can_approve: false, ...overrides }
}

describe('a card’s time', () => {
  it('gives the time of day on the day itself, the day alone before it', () => {
    expect(whenWords('2026-12-11T14:02:00Z', NOW, OPTIONS)).toBe('today at 14:02')
    expect(whenWords('2026-12-09T08:00:00Z', NOW, OPTIONS)).toBe('9 Dec')
  })

  it('says when a shown dashboard changed', () => {
    expect(cardTime(item({ updated_at: '2026-12-11T14:02:00Z' }), NOW, OPTIONS)).toBe('Changed today at 14:02')
    expect(cardTime(item({ updated_at: '2026-12-09T08:00:00Z' }), NOW, OPTIONS)).toBe('Changed 9 Dec')
  })

  it('says who saved a dashboard never shown, or only when when no name is known', () => {
    const fresh = item({ shown: false, updated_at: '2026-12-11T16:20:00Z', updated_by_name: 'Ana' })
    expect(cardTime(fresh, NOW, OPTIONS)).toBe('Saved by Ana today at 16:20')
    const nameless = { ...fresh, updated_by_name: null, created_by_name: null }
    expect(cardTime(nameless, NOW, OPTIONS)).toBe('Saved today at 16:20')
  })
})
