/**
 * PRD-266 P266W3-RVW-1 (D27): the schedule feed carries a paused scheduled task
 * (`paused: true`, US-018a) so the calendar can grey it, and the Calendar tab's
 * badge counted only the work that would run.
 *
 * PRD-292 D2: the Calendar section carries no count at all, paused or not: it
 * counted volume and never asked for action. Only Summary (the Needs-you total),
 * Watchlist and Questions are counted.
 *
 * The shell's data hooks and child tabs are stubbed (the command-center-shell-questions
 * pattern); the focus is the Calendar section in the row.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

const schedule = vi.hoisted(() => ({ items: [] as unknown[] }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), refresh: vi.fn() }),
  usePathname: () => '/command-center',
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => false }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: () => ({ data: { working_now: 0, needs_attention: 0 } }),
  useActivityFeed: () => ({ data: { total: 0, items: [] } }),
  useActivitySchedule: () => ({ data: { scheduled: schedule.items } }),
}))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => ({ data: { grants: [] } }) }))

// Stub the child tabs/strips so the shell renders without their dependency trees.
// PRD-292 Wave 2: the head's number strips, period, Refresh and read-only line (prd292-shell-head.test.tsx).
vi.mock('../numbers-fold', () => ({ CommandCenterNumbers: () => <div /> }))
vi.mock('../use-command-center-period', () => ({ useCommandCenterPeriod: () => ({ period: '1d', setPeriod: vi.fn() }) }))
vi.mock('../use-page-refresh', () => ({ usePageRefresh: () => ({ refresh: vi.fn(), refreshing: false, updated: null }) }))
vi.mock('../viewer-notice', () => ({ ViewerNotice: () => null }))
vi.mock('../summary-tab', () => ({ SummaryTab: () => <div>summary</div> }))
vi.mock('../board-tab', () => ({ BoardTab: () => <div>board</div> }))
vi.mock('../calendar-tab', () => ({ CalendarTab: () => <div>calendar</div> }))
vi.mock('../activity-tab', () => ({ ActivityTab: () => <div>activity</div> }))
vi.mock('../watchlist-tab', () => ({ WatchlistTab: () => <div>watchlist</div> }))
vi.mock('../governance-tab', () => ({ GovernanceTab: () => <div>governance</div> }))
vi.mock('../questions-tab', () => ({ QuestionsTab: () => <div>questions</div> }))
vi.mock('@/components/onboarding/trial-balance-pill', () => ({ TrialBalancePill: () => <div /> }))
vi.mock('@/components/onboarding/setup-checklist-card', () => ({ SetupChecklistCard: () => <div /> }))

import { CommandCenterShell } from '../command-center-shell'

const ACTIVE_TASK = { id: 'task-1', scheduled_task_id: 1, name: 'Morning briefing', type: 'task' }
const PAUSED_TASK = { id: 'task-2', scheduled_task_id: 2, name: 'Weekly digest', type: 'task', paused: true }

afterEach(() => cleanup())

describe('the Calendar section carries no count (PRD-292 D2)', () => {
  it('shows none for one active and one paused task', () => {
    schedule.items = [ACTIVE_TASK, PAUSED_TASK]
    render(<CommandCenterShell />)
    expect(screen.getByRole('link', { name: /Calendar/ }).textContent).toBe('Calendar')
  })

  it('shows none when the only task is paused', () => {
    schedule.items = [PAUSED_TASK]
    render(<CommandCenterShell />)
    expect(screen.getByRole('link', { name: /Calendar/ }).textContent).not.toMatch(/\d/)
  })
})
