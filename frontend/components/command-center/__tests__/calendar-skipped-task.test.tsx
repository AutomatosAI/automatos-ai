/**
 * A one-off scheduled task that was skipped when it was due stays on the Calendar at that time, greyed, with the word
 * beside its name; its menu says why it did not run and can only take it off, and Next up says it was missed.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ScheduleItem } from '@/hooks/use-activity-api'

const feed = vi.hoisted(() => ({ items: [] as unknown[] }))
const statusMutation = vi.hoisted(() => ({ mutate: vi.fn() }))

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }) }))
vi.mock('@/hooks/use-activity-api', () => ({
  activityQueryKeys: { all: ['activity'] },
  useActivitySchedule: () => ({ data: { scheduled: feed.items }, isLoading: false, isError: false, refetch: vi.fn() }),
  useSchedulerHealth: () => ({ data: { healthy: null, last_fired_at: null } }),
}))
vi.mock('@/hooks/use-socials-api', () => ({ useInvalidateSocials: () => vi.fn(async () => []) }))
vi.mock('@/hooks/use-heartbeats-api', () => ({ useToggleHeartbeat: () => ({ mutate: vi.fn() }) }))
vi.mock('@/hooks/use-scheduled-tasks-api', () => ({ useUpdateScheduledTaskStatus: () => statusMutation }))

import { CalendarTab } from '../calendar-tab'

const WHY = 'Nothing could pay for it when it was due.'

/** The feed's item (services/activity_scheduled_task_items.py), due a minute ago. */
function skippedTask(): ScheduleItem {
  return {
    id: 'task-12', scheduled_task_id: 12, task_type: 'one_shot', deliver_as: 'board_task', name: 'Send the menu',
    type: 'task', next_run_at: new Date(Date.now() - 60_000).toISOString(), frequency: 'One-off', agent_name: 'Ops',
    agent_id: null, paused: false, schedule_state: 'skipped', schedule_note: WHY,
  }
}

function showMonth(): HTMLElement {
  feed.items = [skippedTask()]
  render(<CalendarTab />)
  const modes = screen.getByRole('group', { name: 'Calendar mode' })
  fireEvent.click(within(modes).getByRole('button', { name: 'Month' }))
  return document.querySelector<HTMLElement>('.cc-cal-month-evt[data-kind="task"]')!
}

afterEach(() => {
  cleanup()
  statusMutation.mutate.mockReset()
})

describe('a skipped one-off on the Calendar', () => {
  it('is greyed with the word beside its name, and Next up says it was missed', () => {
    const chip = showMonth()

    expect(chip.dataset.paused).toBe('true')
    expect(within(chip).getByText('Skipped')).toBeInTheDocument()
    const nextUp = document.querySelector<HTMLElement>('.cc-cal-nextup')!
    expect(within(nextUp).getByText('Send the menu')).toBeInTheDocument()
    expect(within(nextUp).getByText('missed')).toBeInTheDocument()
  })

  it('says in its menu why it did not run, and can only be taken off', async () => {
    fireEvent.keyDown(showMonth(), { key: 'Enter' })

    expect(await screen.findByText(WHY)).toBeInTheDocument()
    expect(screen.getAllByRole('menuitem').map((entry) => entry.textContent)).toEqual(['Remove from calendar'])
    fireEvent.click(screen.getByText('Remove from calendar'))
    await waitFor(() => expect(statusMutation.mutate).toHaveBeenCalledWith({ taskId: 12, status: 'cancelled' }))
  })
})
