/**
 * PRD-292 §4.7 (US-204, D7) — the Studio lede. One number for "working" in both branches (`working_now`, never
 * `agents_active`); no "Streaming live; switch tabs to drill in"; no "A quiet hour" while the reads load or after
 * they failed.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

type StatsRead = { data?: Record<string, number>; isLoading?: boolean; isError?: boolean }
type NeedsRead = { data?: { total: number }; isLoading?: boolean; isError?: boolean }

const reads = vi.hoisted(() => ({
  stats: {} as StatsRead,
  needs: {} as NeedsRead,
  periods: [] as string[],
}))

vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: (period: string) => {
    reads.periods.push(period)
    return reads.stats
  },
}))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => reads.needs }))

import { CommandCenterLede, LEDE_FAILED, LEDE_LOADING, ledeState } from '../command-center-lede'

const STATS = { working_now: 0, agents_active: 7, tasks_in_queue: 3, needs_attention: 0 }

afterEach(() => {
  cleanup()
  reads.stats = {}
  reads.needs = {}
  reads.periods = []
})

function lede(): string {
  const { container } = render(<CommandCenterLede period="7d" />)
  return (container.querySelector('.cc-sub') as HTMLElement).textContent ?? ''
}

describe('the lede', () => {
  it('busy: counts working_now, the queue and the Needs-you total, and claims no live stream', () => {
    reads.stats = { data: { ...STATS, working_now: 2 } }
    reads.needs = { data: { total: 1 } }
    const text = lede()
    expect(text).toBe('2 agents working, 3 in queue, 1 needs your eyes.')
    expect(text).not.toContain('Streaming live')
    expect(reads.periods).toEqual(['7d'])
  })

  it('busy with one agent and nothing waiting', () => {
    reads.stats = { data: { ...STATS, working_now: 1 } }
    reads.needs = { data: { total: 0 } }
    expect(lede()).toBe('1 agent working, 3 in queue.')
  })

  it('quiet: says "A quiet hour" with working_now, never agents_active', () => {
    reads.stats = { data: STATS }
    reads.needs = { data: { total: 0 } }
    const text = lede()
    expect(text).toBe(
      'A quiet hour. 0 agents working, 3 in queue. Routines keep the lights on while you focus on something else.',
    )
    expect(text).not.toContain('7')
  })

  it('loading: says it is reading, not "A quiet hour"', () => {
    reads.stats = { isLoading: true }
    reads.needs = { isLoading: true }
    expect(lede()).toBe(LEDE_LOADING)
  })

  it('failed: says the numbers could not be loaded, not "A quiet hour"', () => {
    reads.stats = { isError: true }
    reads.needs = { data: { total: 0 } }
    render(<CommandCenterLede period="1d" />)
    expect(screen.getByRole('status')).toHaveTextContent(LEDE_FAILED)
    expect(screen.queryByText(/quiet hour/)).toBeNull()
  })

  it('is not quiet while the Needs-you read is loading or failed', () => {
    reads.stats = { data: STATS }
    reads.needs = { isError: true }
    expect(lede()).toBe('0 agents working, 3 in queue.')
  })
})

describe('ledeState', () => {
  it.each([
    [{ data: { ...STATS, working_now: 2 } }, { data: { total: 0 } }, 'busy'],
    [{ data: STATS }, { data: { total: 4 } }, 'busy'],
    [{ data: STATS }, { data: { total: 0 } }, 'quiet'],
    [{ data: STATS }, {}, 'busy'],
    [{}, { data: { total: 0 } }, 'loading'],
    [{ isError: true }, { data: { total: 0 } }, 'failed'],
  ] as const)('%j + %j is %s', (stats, needs, state) => {
    expect(ledeState(stats as never, needs as never)).toBe(state)
  })
})
