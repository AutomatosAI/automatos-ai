/**
 * PRD-252 R5 — one "Needs you" number. The lede's "need your eyes", the folded
 * line's "need you" (PRD-315 4.9) and the stats strip's ATTENTION show
 * useNeedsYou's total, and so does one section's count. PRD-292 D3: that count sits on Summary, where the Needs you list is,
 * and Board carries none (it never counted Board's tickets). F246: the number
 * has no period, so every counter asks for it the same way. (Auto's pill:
 * auto-now-rail.test.tsx. The widget's rows: needs-you-widget.test.tsx.)
 */
import { describe, it, expect, vi } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'

const needs = vi.hoisted(() => ({ calls: [] as unknown[][] }))

vi.mock('@/hooks/use-needs-you', () => ({
  useNeedsYou: (...args: unknown[]) => {
    needs.calls.push(args)
    return { data: { total: 5, counts: { review: 2, question: 1, approval: 1, stuck: 0, failed: 1 } } }
  },
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), refresh: vi.fn() }),
  usePathname: () => '/command-center',
  useSearchParams: () => new URLSearchParams(),
}))
// The page's own row of sections is drawn (an installed theme's frame that predates SDK 1.8.0).
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => false }))
// The stats' own needs_attention is not what any counter shows any more.
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: () => ({ data: { working_now: 1, agents_active: 1, tasks_in_queue: 0, needs_attention: 99 } }),
  useActivityFeed: () => ({ data: { total: 0, items: [] } }),
  useActivitySchedule: () => ({ data: { scheduled: [] } }),
}))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => ({ data: { grants: [] } }) }))
vi.mock('@/hooks/use-heartbeats-api', () => ({ useHeartbeats: () => ({ data: { heartbeats: [] } }) }))
vi.mock('@/hooks/unified-analytics/cost-headline', () => ({ useCostHeadline: () => ({ data: undefined }) }))
vi.mock('../is-it-working-strip', () => ({ IsItWorkingStrip: () => <div /> }))
// PRD-292 Wave 2: the head's period, Refresh and read-only line (prd292-shell-head.test.tsx). The number strips stay
// real (numbers-fold.tsx draws StatsStrip), so ATTENTION is read where the page draws it.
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
vi.mock('@/components/onboarding/setup-checklist-card', () => ({ SetupChecklistCard: () => <div /> }))

import { CommandCenterShell } from '../command-center-shell'

describe('the one Needs-you number in the Command Centre', () => {
  it('is the Summary count, the lede, the folded line and ATTENTION, whatever the period', () => {
    render(<CommandCenterShell />)

    expect(screen.getByRole('link', { name: /Summary/ }).textContent).toBe('Summary5')
    expect(screen.getByRole('link', { name: /Board/ }).textContent).not.toMatch(/\d/)
    expect(screen.getByText(/need your eyes/).textContent).toContain('5')
    expect(screen.getByRole('link', { name: '5 need you' })).toHaveAttribute('href', '/command-center')
    fireEvent.click(screen.getByRole('button', { name: 'Show the numbers' }))
    const attention = screen.getByText('ATTENTION').closest('.cell') as HTMLElement
    expect(within(attention).getByText('5')).toBeInTheDocument()
    expect(needs.calls.length).toBeGreaterThan(0)
    expect(needs.calls.every((args) => args.length === 0)).toBe(true)
  })
})
