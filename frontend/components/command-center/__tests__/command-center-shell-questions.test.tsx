/**
 * PRD-225 — the Questions section is wired into the Command Center shell with a
 * live count (open question count) and renders when its address is open.
 *
 * The shell's data hooks and child tabs are stubbed; the focus is the row's
 * count = open-question count and the /command-center/questions render path
 * (PRD-292 §4.1: the section comes from the address, not `?tab=`).
 */
import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import type { ComponentType } from 'react'

const questionsData = vi.hoisted(() => ({ current: { grants: [] as unknown[] } }))
const address = vi.hoisted(() => ({ pathname: '/command-center/questions' }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), refresh: vi.fn() }),
  usePathname: () => address.pathname,
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => false }))

vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: () => ({ data: { working_now: 0, needs_attention: 0 } }),
  useActivityFeed: () => ({ data: { total: 0, items: [] } }),
  useActivitySchedule: () => ({ data: { scheduled: [] } }),
}))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: { total: 0 } }) }))
const questionsRead = vi.hoisted(() => vi.fn())
const workspace = vi.hoisted(() => ({ role: 'admin' as string | undefined }))
vi.mock('@/hooks/use-approval-grants', () => ({
  useQuestions: (options?: { enabled?: boolean }) => {
    questionsRead(options)
    return { data: questionsData.current }
  },
}))
vi.mock('@/components/workspace-provider', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/components/workspace-provider')>()),
  useWorkspaceOptional: () => ({ workspace: { role: workspace.role } }),
}))

// next/dynamic as React.lazy: every section but Summary is downloaded when it is opened.
vi.mock('next/dynamic', async () => {
  const React = await import('react')
  return {
    default: (load: () => Promise<ComponentType<Record<string, unknown>>>) => {
      const Lazy = React.lazy(async () => ({ default: await load() }))
      return function Dynamic(props: Record<string, unknown>) {
        return React.createElement(React.Suspense, { fallback: null }, React.createElement(Lazy, props))
      }
    },
  }
})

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
vi.mock('../questions-tab', () => ({ QuestionsTab: () => <div>questions-body</div> }))
// PRD-222's onboarding widget landed in the shell after this test was written
// and calls useWorkspace, so rendering the shell without a WorkspaceProvider
// throws. It is irrelevant to the Questions-tab wiring under test — stub it
// like every other shell child.
vi.mock('@/components/onboarding/setup-checklist-card', () => ({ SetupChecklistCard: () => <div /> }))

import { CommandCenterShell } from '../command-center-shell'

describe('CommandCenterShell — PRD-225 Questions section', () => {
  it('counts the open questions on the Questions link', () => {
    questionsData.current = { grants: [{ id: 1 }, { id: 2 }, { id: 3 }] }
    render(<CommandCenterShell />)
    const link = screen.getByRole('link', { name: /Questions/ })
    expect(link.textContent).toContain('3')
  })

  it('renders the Questions body at /command-center/questions, and marks its link current', async () => {
    questionsData.current = { grants: [] }
    address.pathname = '/command-center/questions'
    render(<CommandCenterShell />)
    expect(await screen.findByText('questions-body')).toBeInTheDocument()
    const link = screen.getByRole('link', { name: /Questions/ })
    expect(link).toHaveAttribute('href', '/command-center/questions')
    expect(link).toHaveAttribute('aria-current', 'page')
    // No count when the count is zero.
    expect(link.textContent).not.toMatch(/\d/)
  })

  // PRD-292 (owner's decision, 4 Dec 2026): every workspace role reads the questions; no role reads none.
  it.each([
    ['admin', true],
    ['editor', true],
    ['member', true],
    ['viewer', true],
    [undefined, false],
  ])('the row reads the open questions for anyone with a workspace role (%s)', (role, enabled) => {
    workspace.role = role
    questionsRead.mockReset()
    render(<CommandCenterShell />)
    expect(questionsRead).toHaveBeenCalledWith({ enabled })
    workspace.role = 'admin'
  })
})
