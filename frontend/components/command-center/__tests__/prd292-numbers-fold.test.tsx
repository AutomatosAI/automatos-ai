/**
 * PRD-292 §4.5 (US-201, D4, D15), PRD-315 4.9 — the numbers fold. Folded by default to one line (what it says:
 * prd315-numbers-line.test.tsx); one real button opens both strips, its name says what pressing does and
 * `aria-expanded` says the state. The choice is kept in this browser per workspace, and not at all without one.
 * §4.9: the strips get the page's period, and know whether the period is on screen (Summary and Activity only).
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { ReactNode } from 'react'
import { fireEvent, render, screen, within } from '@testing-library/react'

const nav = vi.hoisted(() => ({ pathname: '/command-center' }))
const ws = vi.hoisted(() => ({ value: null as null | { workspace: { id: string } | null } }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  usePathname: () => nav.pathname,
  useSearchParams: () => new URLSearchParams(),
}))
vi.mock('@/components/workspace-provider', () => ({ useWorkspaceOptional: () => ws.value }))
vi.mock('../numbers-line', () => ({
  NumbersLine: ({ period, button }: { period: string; button: ReactNode }) => (
    <div data-testid="numbers-line" data-period={period}>{button}</div>
  ),
}))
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

import { CommandCenterNumbers, HIDE_NUMBERS, SHOW_NUMBERS } from '../numbers-fold'
import { numbersFoldedKey } from '../use-numbers-fold'

function workspace(id: string) {
  return { workspace: { id } }
}

beforeEach(() => {
  window.localStorage.clear()
  nav.pathname = '/command-center'
  ws.value = workspace('w1')
})

const press = (name: string) => fireEvent.click(screen.getByRole('button', { name }))

describe('the numbers fold', () => {
  it("starts folded: the line for the page's period, no strip, and a button named for what it does", () => {
    render(<CommandCenterNumbers period="7d" />)
    expect(screen.queryByTestId('stats-strip')).toBeNull()
    expect(screen.queryByTestId('is-it-working-strip')).toBeNull()
    const line = screen.getByTestId('numbers-line')
    expect(line).toHaveAttribute('data-period', '7d')
    const button = within(line).getByRole('button', { name: SHOW_NUMBERS })
    expect(button.tagName).toBe('BUTTON')
    expect(button).toHaveAttribute('aria-expanded', 'false')
  })

  it('opens to both strips, and folds again', () => {
    render(<CommandCenterNumbers period="1d" />)
    press(SHOW_NUMBERS)
    expect(screen.getByTestId('stats-strip')).toBeInTheDocument()
    expect(screen.getByTestId('is-it-working-strip')).toBeInTheDocument()
    expect(screen.queryByTestId('numbers-line')).toBeNull()
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toHaveAttribute('aria-expanded', 'true')
    press(HIDE_NUMBERS)
    expect(screen.queryByTestId('stats-strip')).toBeNull()
    expect(screen.getByTestId('numbers-line')).toBeInTheDocument()
  })

  it('keeps the choice in this browser under a key that names the workspace', () => {
    const first = render(<CommandCenterNumbers period="1d" />)
    press(SHOW_NUMBERS)
    expect(window.localStorage.getItem(numbersFoldedKey('w1'))).toBe('false')
    first.unmount()

    // A reload in the same workspace stays open.
    const again = render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toBeInTheDocument()
    again.unmount()

    // Another workspace has its own choice, folded until changed there.
    ws.value = workspace('w2')
    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: SHOW_NUMBERS })).toBeInTheDocument()
    expect(window.localStorage.getItem(numbersFoldedKey('w2'))).toBeNull()
  })

  it('someone who had folded or opened them before finds them as they were', () => {
    window.localStorage.setItem(numbersFoldedKey('w1'), 'true')
    window.localStorage.setItem(numbersFoldedKey('w2'), 'false')
    const folded = render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: SHOW_NUMBERS })).toBeInTheDocument()
    folded.unmount()
    ws.value = workspace('w2')
    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toBeInTheDocument()
  })

  it('a press before the workspace is known holds once it is, and is kept for it', () => {
    ws.value = { workspace: null }
    const page = render(<CommandCenterNumbers period="1d" />)
    press(SHOW_NUMBERS)
    ws.value = workspace('w1')
    page.rerender(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toBeInTheDocument()
    expect(window.localStorage.getItem(numbersFoldedKey('w1'))).toBe('false')

    // It was that workspace's choice only: the next one starts folded, and folding works as before.
    press(HIDE_NUMBERS)
    expect(window.localStorage.getItem(numbersFoldedKey('w1'))).toBe('true')
    ws.value = workspace('w2')
    page.rerender(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: SHOW_NUMBERS })).toBeInTheDocument()
    expect(window.localStorage.getItem(numbersFoldedKey('w2'))).toBeNull()
  })

  it('keeps nothing when no workspace is known', () => {
    ws.value = null
    const first = render(<CommandCenterNumbers period="1d" />)
    press(SHOW_NUMBERS)
    expect(screen.getByRole('button', { name: HIDE_NUMBERS })).toBeInTheDocument()
    expect(window.localStorage.length).toBe(0)
    first.unmount()

    render(<CommandCenterNumbers period="1d" />)
    expect(screen.getByRole('button', { name: SHOW_NUMBERS })).toBeInTheDocument()
  })
})

describe('the period the strips are given', () => {
  it('is the page’s, shown beside them on Summary and Activity', () => {
    render(<CommandCenterNumbers period="7d" />)
    press(SHOW_NUMBERS)
    expect(screen.getByTestId('stats-strip')).toHaveAttribute('data-period', '7d')
    expect(screen.getByTestId('stats-strip')).toHaveAttribute('data-period-visible', 'true')
    expect(screen.getByTestId('is-it-working-strip')).toHaveAttribute('data-period-visible', 'true')
  })

  it('is not on screen on a section that draws no select, so every card names its window', () => {
    nav.pathname = '/command-center/board'
    render(<CommandCenterNumbers period="1d" />)
    press(SHOW_NUMBERS)
    expect(screen.getByTestId('stats-strip')).toHaveAttribute('data-period-visible', 'false')
    expect(screen.getByTestId('is-it-working-strip')).toHaveAttribute('data-period-visible', 'false')
  })
})
