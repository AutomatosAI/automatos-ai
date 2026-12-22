/**
 * PRD-315 2.4: Upcoming lists what runs next. The feed also carries deadlines that have passed, and the widget took
 * its first five rows as they came: a late deadline stood first and the next run was left out. It is now read as the
 * Calendar's Next up is (`soonestFirst`): soonest first, and here with nothing whose time has passed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import type { ScheduleItem } from '@/hooks/use-activity-api'

const query = vi.hoisted(() => ({
  data: undefined as { scheduled: unknown[]; scheduler_active: boolean } | undefined,
  isLoading: false,
  isError: false,
}))
vi.mock('@/hooks/use-activity-api', () => ({ useActivitySchedule: () => query }))

import { soonestFirst } from '@/components/command-center/calendar-actions'
import { ScheduleWidget } from '../schedule-widget'

const NOW = new Date(2026, 5, 10, 9, 0, 0)

function at(day: number, hour: number): string {
  return new Date(2026, 5, day, hour, 0, 0).toISOString()
}

function item(name: string, next_run_at: string | null, more: Partial<ScheduleItem> = {}): ScheduleItem {
  return { id: name, name, type: 'routine', next_run_at, frequency: 'Daily', agent_name: null, agent_id: null, ...more }
}

const FEED = [
  item('Late invoice', at(8, 12), { type: 'task_due' }),
  item('Friday report', at(12, 16)),
  item('Early check', at(10, 7)),
  item('No time yet', null),
  item('Thursday post', at(11, 10)),
  item('Paused digest', at(10, 10), { type: 'task', paused: true }),
  item('Next check', at(10, 9)),
  item('Lunch count', at(10, 13)),
]

function upcoming(): string[] {
  render(<ScheduleWidget />)
  const heading = screen.getByText('Upcoming')
  return Array.from(heading.parentElement!.querySelectorAll('.truncate')).map((row) => row.textContent ?? '')
}

beforeEach(() => {
  vi.useFakeTimers({ now: NOW, toFake: ['Date'] })
  query.data = { scheduled: FEED, scheduler_active: true }
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('Upcoming in the Schedule widget (PRD-315 2.4)', () => {
  it('lists what runs next, soonest first, and nothing whose time has passed', () => {
    expect(upcoming()).toEqual(['Next check', 'Lunch count', 'Thursday post', 'Friday report'])
  })

  it('keeps the soonest when there are more than it shows', () => {
    const later = Array.from({ length: 6 }, (_, i) => item(`Later ${i}`, at(13 + i, 9)))
    query.data = { scheduled: [...later, item('Next check', at(10, 9))], scheduler_active: true }
    expect(upcoming()).toEqual(['Next check', 'Later 0', 'Later 1', 'Later 2', 'Later 3'])
  })

  it('leaves the feed it was given in its own order', () => {
    const names = FEED.map((each) => each.name)
    soonestFirst(FEED, NOW.getTime())
    expect(FEED.map((each) => each.name)).toEqual(names)
  })
})
