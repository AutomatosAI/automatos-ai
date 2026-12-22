/**
 * PRD-292 Wave 2 — the Studio Command Center's head.
 * - §4.9 (US-207): the period select is drawn only on the sections it changes (Summary, Activity); the period is the
 *   address's (useCommandCenterPeriod), and a link in the row keeps it where the target shows it.
 * - §4.5 (US-201): the two strips are one element, CommandCenterNumbers, handed the period.
 * - §4.10 (US-208): the read-only line is mounted in the head.
 * - §4.7 (US-203): Refresh invalidates every read (react-query), is disabled and spins while its refetches run, then
 *   says "Updated <time>". It no longer calls router.refresh().
 */
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

const address = vi.hoisted(() => ({ pathname: '/command-center' }))
const periodState = vi.hoisted(() => ({ period: '1d' as string, setPeriod: vi.fn() }))
const numbersProps = vi.hoisted(() => ({ calls: [] as Array<{ period: string }> }))
const routerRefresh = vi.hoisted(() => vi.fn())

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: vi.fn(), replace: vi.fn(), refresh: routerRefresh }),
  usePathname: () => address.pathname,
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, scroll: _scroll, ...rest }: { href: string; children?: ReactNode; scroll?: boolean }) => (
    <a href={href} {...rest}>{children}</a>
  ),
}))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => false }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: () => ({ data: { working_now: 2, agents_active: 9, tasks_in_queue: 1, needs_attention: 0 } }),
}))
vi.mock('@/hooks/use-board-event-stream', () => ({ useBoardEventStream: () => undefined }))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-watches-api', () => ({ useWatches: () => ({ data: { total: 0 } }) }))
vi.mock('@/hooks/use-approval-grants', () => ({ useQuestions: () => ({ data: { grants: [] } }) }))
vi.mock('../use-command-center-period', () => ({ useCommandCenterPeriod: () => periodState }))
vi.mock('../numbers-fold', () => ({
  CommandCenterNumbers: (props: { period: string }) => {
    numbersProps.calls.push(props)
    return <div data-testid="numbers" data-period={props.period} />
  },
}))
vi.mock('../viewer-notice', () => ({ ViewerNotice: () => <div data-testid="viewer-notice" /> }))
vi.mock('../summary-tab', () => ({ SummaryTab: () => <div>summary</div> }))
vi.mock('../board-tab', () => ({ BoardTab: () => <div>board</div> }))
vi.mock('../calendar-tab', () => ({ CalendarTab: () => <div>calendar</div> }))
vi.mock('../activity-tab', () => ({ ActivityTab: () => <div>activity</div> }))
vi.mock('../watchlist-tab', () => ({ WatchlistTab: () => <div>watchlist</div> }))
vi.mock('../governance-tab', () => ({ GovernanceTab: () => <div>governance</div> }))
vi.mock('../questions-tab', () => ({ QuestionsTab: () => <div>questions</div> }))
vi.mock('@/components/onboarding/setup-checklist-card', () => ({ SetupChecklistCard: () => <div /> }))

import { CommandCenterShell } from '../command-center-shell'

function draw(client = new QueryClient()) {
  return render(
    <QueryClientProvider client={client}>
      <CommandCenterShell />
    </QueryClientProvider>,
  )
}

afterEach(() => {
  cleanup()
  address.pathname = '/command-center'
  periodState.period = '1d'
  numbersProps.calls = []
  routerRefresh.mockReset()
})

describe('the period select (PRD-292 §4.9)', () => {
  it.each([
    ['/command-center', true],
    ['/command-center/activity', true],
    ['/command-center/board', false],
    ['/command-center/calendar', false],
    ['/command-center/watchlist', false],
    ['/command-center/questions', false],
    ['/command-center/governance', false],
  ])('at %s is drawn: %s', (pathname, drawn) => {
    address.pathname = pathname
    draw()
    expect(screen.queryByRole('combobox', { name: 'Period' }) !== null).toBe(drawn)
  })

  it("shows the address's period and writes a choice back through the hook", () => {
    periodState.period = '30d'
    draw()
    const select = screen.getByRole('combobox', { name: 'Period' }) as HTMLSelectElement
    expect(select.value).toBe('30d')
    fireEvent.change(select, { target: { value: '7d' } })
    expect(periodState.setPeriod).toHaveBeenCalledWith('7d')
  })

  it('a link in the row keeps the period where the target shows it, and only there', () => {
    periodState.period = '7d'
    draw()
    const row = screen.getByRole('navigation', { name: 'Command Center sections' })
    expect(within(row).getAllByRole('link').map((link) => link.getAttribute('href'))).toEqual([
      '/command-center?period=7d', '/command-center/board', '/command-center/calendar', '/command-center/activity?period=7d',
      '/command-center/watchlist', '/command-center/questions', '/command-center/governance',
    ])
  })
})

describe('the head mounts the numbers and the read-only line', () => {
  it('draws CommandCenterNumbers once, with the period', () => {
    periodState.period = '90d'
    draw()
    expect(screen.getAllByTestId('numbers')).toHaveLength(1)
    expect(screen.getByTestId('numbers')).toHaveAttribute('data-period', '90d')
  })

  it('draws ViewerNotice in the head', () => {
    const { container } = draw()
    expect(within(container.querySelector('.cc-head') as HTMLElement).getByTestId('viewer-notice')).toBeInTheDocument()
  })
})

describe('Refresh (PRD-292 §4.7, US-203)', () => {
  it('invalidates every read, is busy until the refetches end, then says when', async () => {
    const client = new QueryClient()
    let finish: () => void = () => undefined
    const invalidate = vi
      .spyOn(client, 'invalidateQueries')
      .mockImplementation(() => new Promise<void>((resolve) => { finish = resolve }))
    draw(client)
    const button = screen.getByRole('button', { name: /Refresh/ })
    expect(screen.queryByText(/^Updated /)).toBeNull()

    fireEvent.click(button)
    expect(invalidate).toHaveBeenCalledTimes(1)
    expect(invalidate).toHaveBeenCalledWith()
    expect(button).toBeDisabled()
    expect(button.querySelector('svg')).toHaveClass('animate-spin')

    await act(async () => finish())
    expect(button).not.toBeDisabled()
    expect(button.querySelector('svg')).not.toHaveClass('animate-spin')
    expect(screen.getByRole('status')).toHaveTextContent(/^Updated \d{2}:\d{2}$/)
    expect(routerRefresh).not.toHaveBeenCalled()
  })
})
