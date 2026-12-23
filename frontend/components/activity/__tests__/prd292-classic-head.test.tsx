/**
 * PRD-292 Wave 2 — the Classic Command Center's head.
 * - §4.9 (US-207): the period select only on Summary and Activity; the period is the address's.
 * - §4.10 (US-208): the read-only line is mounted.
 * - §4.7 (US-203): Refresh (which had no click handler) invalidates every read, is busy while they refetch, then says
 *   "Updated <time>".
 * - §4.7 (US-204): the lede no longer says "Everything streams live; replay any window to the second."
 * - §4.7 (US-205): a failed stats read shows the four workforce cards as muted dashes, never 0 in a healthy colour.
 */
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const nav = vi.hoisted(() => ({ pathname: '/command-center' }))
const periodState = vi.hoisted(() => ({ period: '7d' as string, setPeriod: vi.fn() }))
const statsRead = vi.hoisted(() => ({ current: { data: undefined } as { data?: unknown; isError?: boolean }, periods: [] as string[] }))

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
vi.mock('next/dynamic', () => ({ default: () => () => <div data-testid="lazy-body" /> }))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => true }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ lede, actions }: { lede?: string; actions?: ReactNode }) => (
    <header>
      <p data-testid="lede">{lede}</p>
      {actions}
    </header>
  ),
}))
vi.mock('@/components/shared/stats-bar', () => ({ StatsBar: () => <div /> }))
vi.mock('../use-classic-vitals', () => ({ useClassicVitals: () => [] }))
// The numbers start folded to a line with reads of its own (prd315-numbers-line.test.tsx).
vi.mock('@/components/command-center/numbers-line', () => ({ NumbersLine: () => <div data-testid="numbers-line" /> }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: (period: string) => {
    statsRead.periods.push(period)
    return statsRead.current
  },
}))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => ({ data: { grants: [] } }) }))
vi.mock('@/components/proactive/command-center-read', () => ({ CommandCenterRead: () => <div /> }))
vi.mock('../activity-feed', () => ({ ActivityFeed: () => <div /> }))
vi.mock('@/components/command-center/calendar-tab', () => ({ CalendarTab: () => <div /> }))
vi.mock('@/components/command-center/watchlist-tab', () => ({ WatchlistTab: () => <div /> }))
vi.mock('@/components/command-center/questions-tab', () => ({ QuestionsTab: () => <div /> }))
vi.mock('@/components/command-center/governance-tab', () => ({ GovernanceTab: () => <div /> }))
vi.mock('@/components/command-center/use-command-center-period', () => ({ useCommandCenterPeriod: () => periodState }))
vi.mock('@/components/command-center/viewer-notice', () => ({ ViewerNotice: () => <div data-testid="viewer-notice" /> }))

import { ActivityPage, CLASSIC_LEDE, NOT_LOADED_VALUE, workforceStats } from '../activity-page'

function draw(client = new QueryClient()) {
  return render(
    <QueryClientProvider client={client}>
      <ActivityPage />
    </QueryClientProvider>,
  )
}

afterEach(() => {
  cleanup()
  nav.pathname = '/command-center'
  statsRead.current = { data: undefined }
  statsRead.periods = []
})

describe('the Classic period select', () => {
  it.each([
    ['/command-center', true],
    ['/command-center/activity', true],
    ['/command-center/board', false],
    ['/command-center/calendar', false],
    ['/command-center/watchlist', false],
    ['/command-center/questions', false],
    ['/command-center/governance', false],
  ])('at %s is drawn: %s', (pathname, drawn) => {
    nav.pathname = pathname
    draw()
    expect(screen.queryByRole('combobox', { name: 'Period' }) !== null).toBe(drawn)
  })

  it("reads the stats for the address's period", () => {
    draw()
    expect(statsRead.periods).toContain('7d')
  })
})

describe('the Classic head', () => {
  it('mounts the read-only line', () => {
    draw()
    expect(screen.getByTestId('viewer-notice')).toBeInTheDocument()
  })

  it('says what the page shows, and claims no live stream or replay', () => {
    draw()
    const lede = screen.getByTestId('lede')
    expect(lede).toHaveTextContent(CLASSIC_LEDE)
    expect(lede.textContent).not.toMatch(/streams live|replay any window/)
  })

  it('Refresh invalidates every read, is busy until they refetch, then says when', async () => {
    const client = new QueryClient()
    let finish: () => void = () => undefined
    const invalidate = vi
      .spyOn(client, 'invalidateQueries')
      .mockImplementation(() => new Promise<void>((resolve) => { finish = resolve }))
    draw(client)
    const button = screen.getByRole('button', { name: 'Refresh' })

    fireEvent.click(button)
    expect(invalidate).toHaveBeenCalledWith()
    expect(button).toBeDisabled()
    expect(button.querySelector('svg')).toHaveClass('animate-spin')

    await act(async () => finish())
    expect(button).not.toBeDisabled()
    expect(screen.getByRole('status')).toHaveTextContent(/^Updated \d{2}:\d{2}$/)
  })
})

describe('the workforce cards (US-205)', () => {
  it('show the numbers when the read answers', () => {
    const stats = workforceStats({ data: { working_now: 2, agents_active: 3, tasks_in_queue: 4, needs_attention: 1 } as never })
    expect(stats.map((s) => s.value)).toEqual([2, 3, 4, 1])
  })

  it('show a muted dash for each card when the read failed', () => {
    const stats = workforceStats({ isError: true })
    expect(stats.map((s) => s.value)).toEqual([NOT_LOADED_VALUE, NOT_LOADED_VALUE, NOT_LOADED_VALUE, NOT_LOADED_VALUE])
    expect(stats.every((s) => s.iconColor === 'text-muted-foreground')).toBe(true)
  })

  it('keep the loading look (0, own colours) while the read is on its way', () => {
    const stats = workforceStats({})
    expect(stats.map((s) => s.value)).toEqual([0, 0, 0, 0])
    expect(stats[0].iconColor).toBe('text-[hsl(var(--info))]')
  })
})
