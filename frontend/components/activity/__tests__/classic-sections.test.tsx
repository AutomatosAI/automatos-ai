/**
 * PRD-292 §4.1 (US-103, D1) and §4.3 (US-105) — the Classic Command Centre draws the section its address names, from
 * Studio's seven (Activity in place of the old Feed and History), and draws its own row of sections only where the
 * chrome on screen does not draw the menu's sub-entries; there each section is a link to its address, the current
 * one marked, with the counts of the sections that ask for action (Summary's Needs-you total, live watches, open
 * questions; none on Board, Calendar or Activity, D2 and D3).
 */
import type { ComponentType, ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ pathname: '/command-center' }))
const chrome = vi.hoisted(() => ({ subEntriesDrawn: true }))

vi.mock('next/navigation', () => ({
  usePathname: () => nav.pathname,
  useRouter: () => ({ push: vi.fn(), replace: vi.fn() }),
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, scroll: _scroll, ...rest }: { href: string; children?: ReactNode; scroll?: boolean }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
// next/dynamic as React.lazy: each section is downloaded when it is opened.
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
vi.mock('../widgets/command-centre-dashboard', () => ({ CommandCentreDashboard: () => <div data-testid="body-widgets" /> }))
vi.mock('../board', () => ({ BoardView: () => <div data-testid="body-board" /> }))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => chrome.subEntriesDrawn }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, titleAccent }: { title: string; titleAccent: string }) => <h1>{`${title} ${titleAccent}`}</h1>,
}))
vi.mock('@/components/shared/stats-bar', () => ({ StatsBar: () => <div /> }))
vi.mock('../use-classic-vitals', () => ({ useClassicVitals: () => [] }))
// The numbers start folded to a line with reads of its own (prd315-numbers-line.test.tsx).
vi.mock('@/components/command-center/numbers-line', () => ({ NumbersLine: () => <div data-testid="numbers-line" /> }))
vi.mock('@/hooks/use-activity-api', () => ({ useActivityStats: () => ({ data: undefined }) }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: { total: 4 } }) }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: { total: 2 } }) }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => ({ data: { grants: [{ id: 1 }] } }) }))
// The open questions are counted for a role that answers them (use-section-counts.ts).
vi.mock('@/components/workspace-provider', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/components/workspace-provider')>()),
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', role: 'admin' }, isLoading: false, canEdit: true }),
}))
vi.mock('@/components/proactive/command-center-read', () => ({ CommandCenterRead: () => <div data-testid="body-summary" /> }))
vi.mock('../activity-feed', () => ({ ActivityFeed: () => <div data-testid="body-activity" /> }))
vi.mock('@/components/command-center/calendar-tab', () => ({ CalendarTab: () => <div data-testid="body-calendar" /> }))
vi.mock('@/components/command-center/watchlist-tab', () => ({ WatchlistTab: () => <div data-testid="body-watchlist" /> }))
vi.mock('@/components/command-center/questions-tab', () => ({ QuestionsTab: () => <div data-testid="body-questions" /> }))
vi.mock('@/components/command-center/governance-tab', () => ({
  GovernanceTab: ({ variant }: { variant?: string }) => <div data-testid="body-governance">{variant}</div>,
}))
// PRD-292 Wave 2: the head's period, Refresh and read-only line (prd292-classic-head.test.tsx covers them).
vi.mock('@/components/command-center/use-command-center-period', () => ({
  useCommandCenterPeriod: () => ({ period: '1d', setPeriod: vi.fn() }),
}))
vi.mock('@/components/command-center/use-page-refresh', () => ({
  usePageRefresh: () => ({ refresh: vi.fn(), refreshing: false, updated: null }),
}))
vi.mock('@/components/command-center/viewer-notice', () => ({ ViewerNotice: () => null }))

import { ActivityPage } from '../activity-page'

const BODIES = ['body-summary', 'body-widgets', 'body-board', 'body-activity', 'body-calendar', 'body-watchlist', 'body-questions', 'body-governance']
const drawnBodies = () => BODIES.filter((id) => screen.queryByTestId(id) !== null)

afterEach(() => {
  cleanup()
  nav.pathname = '/command-center'
  chrome.subEntriesDrawn = true
})

describe('the Classic Command Centre reads its section from the address', () => {
  it.each([
    ['/command-center', ['body-summary', 'body-widgets']],
    ['/command-center/board', ['body-board']],
    ['/command-center/activity', ['body-activity']],
    ['/command-center/calendar', ['body-calendar']],
    ['/command-center/watchlist', ['body-watchlist']],
    ['/command-center/questions', ['body-questions']],
    ['/command-center/governance', ['body-governance']],
    ['/command-center/nowhere', ['body-summary', 'body-widgets']],
  ])('%s draws %s', async (pathname, bodies) => {
    nav.pathname = pathname
    render(<ActivityPage />)
    await waitFor(() => expect(drawnBodies()).toEqual(bodies))
  })

  it('draws Governance in its classic variant', async () => {
    nav.pathname = '/command-center/governance'
    render(<ActivityPage />)
    expect(await screen.findByTestId('body-governance')).toHaveTextContent('classic')
  })
})

describe("the Classic page's own row of sections", () => {
  it('is not drawn where the chrome on screen draws the sub-entries', () => {
    render(<ActivityPage />)
    expect(screen.queryByRole('navigation', { name: 'Command Center sections' })).toBeNull()
  })

  it('is drawn otherwise, as seven links to their addresses, the current one marked', () => {
    chrome.subEntriesDrawn = false
    nav.pathname = '/command-center/activity'
    render(<ActivityPage />)
    const row = screen.getByRole('navigation', { name: 'Command Center sections' })
    const links = within(row).getAllByRole('link')
    expect(links.map((link) => link.getAttribute('href'))).toEqual([
      '/command-center', '/command-center/board', '/command-center/calendar', '/command-center/activity',
      '/command-center/watchlist', '/command-center/questions', '/command-center/governance',
    ])
    expect(links.filter((link) => link.getAttribute('aria-current') === 'page').map((link) => link.textContent)).toEqual(['Activity'])
    expect(within(row).queryByText('Feed')).toBeNull()
    expect(within(row).queryByText('History')).toBeNull()
  })

  it('counts Summary, Watchlist and Questions only', () => {
    chrome.subEntriesDrawn = false
    render(<ActivityPage />)
    const row = screen.getByRole('navigation', { name: 'Command Center sections' })
    const text = within(row).getAllByRole('link').map((link) => link.textContent)
    expect(text).toEqual(['Summary(4)', 'Board', 'Calendar', 'Activity', 'Watchlist(2)', 'Questions(1)', 'Governance'])
  })
})
