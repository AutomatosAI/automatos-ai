/**
 * PRD-319 US-105: a Playbook whose timer is held or unpaid stays on the Calendar, greyed like a paused task, with
 * the word beside its name, and Next up skips it.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { ScheduleItem } from '@/hooks/use-activity-api'

const feed = vi.hoisted(() => ({ items: [] as unknown[] }))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/hooks/use-activity-api', () => ({
  activityQueryKeys: { all: ['activity'] },
  useActivitySchedule: () => ({ data: { scheduled: feed.items }, isLoading: false, isError: false, refetch: vi.fn() }),
  useSchedulerHealth: () => ({ data: { healthy: null, last_fired_at: null } }),
}))
vi.mock('@/hooks/use-socials-api', () => ({ useInvalidateSocials: () => vi.fn(async () => []) }))
vi.mock('@/hooks/use-heartbeats-api', () => ({ useToggleHeartbeat: () => ({ mutate: vi.fn() }) }))
vi.mock('@/hooks/use-scheduled-tasks-api', () => ({ useUpdateScheduledTaskStatus: () => ({ mutate: vi.fn() }) }))

import { CalendarTab } from '../calendar-tab'
import { isPausedItem, soonestFirst } from '../calendar-actions'

function timer(schedule_state: 'on' | 'held' | 'unpaid'): ScheduleItem {
  const at = new Date()
  at.setHours(12, 0, 0, 0)
  return {
    id: `recipe-${schedule_state}`, playbook_id: 4, name: `${schedule_state} digest`, type: 'recipe',
    next_run_at: at.toISOString(), frequency: '0 12 * * *', agent_name: null, agent_id: null, schedule_state,
  }
}

afterEach(cleanup)

describe('a stopped Playbook timer on the Calendar', () => {
  it('is greyed and skipped by Next up, and a timer that is on is not', () => {
    expect([timer('held'), timer('unpaid'), timer('on')].map(isPausedItem)).toEqual([true, true, false])
    expect(soonestFirst([timer('held'), timer('unpaid'), timer('on')], 0).map((i) => i.id)).toEqual(['recipe-on'])
  })

  it.each([['held', 'Held'], ['unpaid', 'Unpaid']] as const)('says %s beside its name', (state, word) => {
    feed.items = [timer(state)]
    render(<CalendarTab />)

    expect(screen.getAllByText(word).length).toBeGreaterThan(0)
    expect(screen.queryByText('Paused')).not.toBeInTheDocument()
  })
})
