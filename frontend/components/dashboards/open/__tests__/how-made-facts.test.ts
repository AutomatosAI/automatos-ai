/**
 * PRD-300 US-212, US-216 — "How this is made" for a tile of an open dashboard reads the tile's feed from the latest
 * `/data` when it holds it, and from the read's own figures before any `/data` arrives.
 */
import { describe, expect, it } from 'vitest'

import { orderState, readMessage, TASKS_STATE } from '@/lib/dashboards/__tests__/fixtures'
import type { DashboardData } from '@/lib/dashboards/types'

import { howMadeFacts } from '../how-made-facts'

const MESSAGES = [readMessage(42)]
const LATER = '2026-12-11T09:00:00Z'

function data(): DashboardData {
  const orders = orderState(50, { fetched_at: LATER })
  return {
    messages: [{ version: '1.0', updateDataModel: { surfaceId: 's', path: '/feeds', value: { orders, tasks: TASKS_STATE } } }],
    refreshed_at: LATER,
    feeds: { orders, tasks: TASKS_STATE },
  }
}

describe('what How this is made is given', () => {
  it('takes the tile’s feed from the latest figures', () => {
    const facts = howMadeFacts(MESSAGES, data(), 'orders_count')
    expect(facts?.label).toBe('Orders since Monday')
    expect(facts?.kind).toBe('Stat')
    expect(facts?.feed?.fetched_at).toBe(LATER)
  })

  it('takes it from the read before any figures were read again', () => {
    expect(howMadeFacts(MESSAGES, undefined, 'orders_count')?.feed?.fetched_at).toBe('2026-12-10T21:02:00Z')
  })

  it('gives nothing for an id that is no tile', () => {
    expect(howMadeFacts(MESSAGES, data(), 'intro')).toBeNull()
    expect(howMadeFacts(MESSAGES, data(), 'missing')).toBeNull()
  })
})
