/**
 * PRD-292 §4.5 (US-201, D4, D15) — the numbers fold. Open by default with both strips; one real button folds them to
 * one line of the four workforce numbers, each still a link (§4.8); its name says what pressing does and
 * `aria-expanded` says the state. The choice is kept in this browser per workspace, and not at all without one.
 * §4.9: the strips get the page's period, and know whether the period is on screen (Summary and Activity only).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { fireEvent, render, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ pathname: '/command-center' }))
const ws = vi.hoisted(() => ({ value: null as null | { workspace: { id: string } | null } }))
const reads = vi.hoisted(() => ({
  stats: { data: { working_now: 3, agents_active: 2, tasks_in_queue: 4 } } as { data?: unknown; isError?: boolean },
  needsYou: { data: { total: 5 } } as { data?: unknown; isError?: boolean },
  statsPeriods: [] as unknown[],
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  usePathname: () => nav.pathname,
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ws.value }))
vi.mock('@/hooks/use-activity-api', () => ({
  useActivityStats: (period: unknown) => {
    reads.statsPeriods.push(period)
    return reads.stats
  },
}))
vi.mock('@/hooks/use-needs-you', () => ({ useNeedsYou: () => reads.needsYou }))
vi.mock('../stats-strip', () => ({
  StatsStrip: ({ frame }: { frame: { period: string; periodVisible: boolean } }) => (
    <div data-testid="stats-strip" data-period={frame.period} data-period-visible={String(frame.periodVisible)} />
  ),
}))
vi.mock('../is-it-working-strip', () => ({
  IsItWorkingStrip: ({ frame }: { frame: { period: string; periodVisible: boolean } }) => (
    <div data-testid="is-it-working-strip" data-period={frame.period} data-period-visible={String(frame.periodVisible)} />
  ),
}))

import { CommandCenterNumbers, FOLDED_NUMBERS_LABEL, HIDE_NUMBERS, SHOW_NUMBERS } from '../numbers-fold'
import { numbersFoldedKey } from '../use-numbers-fold'

function workspace(id: string) {
  return { workspace: { id } }
}

beforeEach(() => {
  window.localStorage.clear()
  nav.pathname = '/command-center'
  ws.value = workspace('w1')
  reads.stats = { data: { working_now: 3, agents_active: 2, tasks_in_queue: 4 } }
  reads.needsYou = { data: { total: 5 } }
  reads.statsPeriods = []
})

describe('the numbers fold', () => {
  it('is open by default: both strips, and a button named for what it does', () => {
    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByTestId('stats-strip')).toBeInTheDocument()
    expect(screen.getByTestId('is-it-working-strip')).toBeInTheDocument()
    const button = screen.getByRole('button', { name: HIDE_NUMBERS })
    expect(button.tagName).toBe('BUTTON')
    expect(button).toHaveAttribute('aria-expanded', 'true')
    expect(screen.queryByRole('group', { name: FOLDED_NUMBERS_LABEL })).toBeNull()
  })

  it('folds to one line of the four workforce numbers, each a link to its list', () => {
    render(<CommandCenterNumbers period="1d" />)
    fireEvent.click(screen.getByRole('button', { name: HIDE_NUMBERS }))

    expect(screen.queryByTestId('stats-strip')).toBeNull()
    expect(screen.queryByTestId('is-it-working-strip')).toBeNull()
    const line = screen.getByRole('group', { name: FOLDED_NUMBERS_LABEL })
    const links = within(line).getAllByRole('link')
    expect(links.map((link) => [link.textContent, link.getAttribute('href')])).toEqual([
      ['WORKING3', '/command-center/board'],
      ['AGENTS2', '/agents'],
      ['QUEUE4', '/command-center/board'],
      ['ATTENTION5', '/command-center'],
    ])
    // All four count what is true now, which is not the period's window.
    expect(within(line).getByText('now')).toBeInTheDocument()
    const show = within(line).getByRole('button', { name: SHOW_NUMBERS })
    expect(show).toHaveAttribute('aria-expanded', 'false')
  })

  it('opens again from the folded line', () => {
    render(<CommandCenterNumbers period="1d" />)
    fireEvent.click(screen.getByRole('button', { name: HIDE_NUMBERS }))
    fireEvent.click(screen.getByRole('button', { name: SHOW_NUMBERS }))
    expect(screen.getByTestId('stats-strip')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toHaveAttribute('aria-expanded', 'true')
  })

  it('keeps the choice in this browser under a key that names the workspace', () => {
    const first = render(<CommandCenterNumbers period="1d" />)
    fireEvent.click(screen.getByRole('button', { name: HIDE_NUMBERS }))
    expect(window.localStorage.getItem(numbersFoldedKey('w1'))).toBe('true')
    first.unmount()

    // A reload in the same workspace stays folded.
    const again = render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: SHOW_NUMBERS })).toBeInTheDocument()
    again.unmount()

    // Another workspace has its own choice, open until changed there.
    ws.value = workspace('w2')
    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toBeInTheDocument()
    expect(window.localStorage.getItem(numbersFoldedKey('w2'))).toBeNull()
  })

  it('keeps nothing when no workspace is known', () => {
    ws.value = null
    const first = render(<CommandCenterNumbers period="1d" />)
    fireEvent.click(screen.getByRole('button', { name: HIDE_NUMBERS }))
    expect(screen.getByRole('button', { name: SHOW_NUMBERS })).toBeInTheDocument()
    expect(window.localStorage.length).toBe(0)
    first.unmount()

    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toBeInTheDocument()
  })

  it('folded, a failed read is a dash, never a 0', () => {
    window.localStorage.setItem(numbersFoldedKey('w1'), 'true')
    reads.stats = { data: undefined, isError: true }
    render(<CommandCenterNumbers period="1d" />)
    const line = screen.getByRole('group', { name: FOLDED_NUMBERS_LABEL })
    const working = within(line).getByText('WORKING').closest('a') as HTMLElement
    expect(working.textContent).toBe('WORKING—')
    expect(within(line).getByText('AGENTS').closest('a')?.textContent).toBe('AGENTS—')
    expect(within(line).getByText('QUEUE').closest('a')?.textContent).toBe('QUEUE—')
    expect(within(line).getByText('ATTENTION').closest('a')?.textContent).toBe('ATTENTION5')
  })

  it('reads the folded numbers over the page’s period', () => {
    window.localStorage.setItem(numbersFoldedKey('w1'), 'true')
    render(<CommandCenterNumbers period="30d" />)
    expect(reads.statsPeriods).toContain('30d')
  })
})

describe('the period the strips are given', () => {
  it('is the page’s, shown beside them on Summary and Activity', () => {
    render(<CommandCenterNumbers period="7d" />)
    expect(screen.getByTestId('stats-strip')).toHaveAttribute('data-period', '7d')
    expect(screen.getByTestId('stats-strip')).toHaveAttribute('data-period-visible', 'true')
    expect(screen.getByTestId('is-it-working-strip')).toHaveAttribute('data-period-visible', 'true')
  })

  it('is not on screen on a section that draws no select, so every card names its window', () => {
    nav.pathname = '/command-center/board'
    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByTestId('stats-strip')).toHaveAttribute('data-period-visible', 'false')
    expect(screen.getByTestId('is-it-working-strip')).toHaveAttribute('data-period-visible', 'false')
  })
})
