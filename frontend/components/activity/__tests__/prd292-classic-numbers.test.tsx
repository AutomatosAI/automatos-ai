/**
 * PRD-292 §4.5 (US-201, D4) — Classic's two rows of number cards fold to one line, the same as Studio's
 * (numbers-line.tsx). Folded by default (PRD-315 4.9); the button says what pressing does and carries
 * `aria-expanded`.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import type { StatItem } from '@/components/shared/stats-bar'

vi.mock('@/components/shared/stats-bar', () => ({
  StatsBar: ({ stats }: { stats: StatItem[] }) => <div data-testid="row">{stats.map((s) => s.label).join(',')}</div>,
}))

vi.mock('@/components/command-center/numbers-line', () => ({
  NumbersLine: ({ period, button }: { period: string; button: ReactNode }) => <div data-testid="line" data-period={period}>{button}</div>,
}))

import { ClassicNumbers, HIDE_NUMBERS, SHOW_NUMBERS } from '../classic-numbers'

const item = (label: string): StatItem => ({ label, value: 1 }) as StatItem
const WORKFORCE = ['Working Now', 'Agents Active', 'Tickets in Queue', 'Needs Attention'].map(item)
const VITALS = ['Activation', 'Mission success rate'].map(item)

afterEach(() => {
  cleanup()
  localStorage.clear()
})

const draw = (vitals: StatItem[] = VITALS) => render(<ClassicNumbers workforce={WORKFORCE} vitals={vitals} period="7d" />)

describe("Classic's numbers fold", () => {
  it("starts folded to the line, for the page's period, with a Show button that says it is closed", () => {
    draw()
    expect(screen.queryByTestId('row')).toBeNull()
    expect(screen.getByTestId('line')).toHaveAttribute('data-period', '7d')
    const button = within(screen.getByTestId('line')).getByRole('button', { name: SHOW_NUMBERS })
    expect(button.tagName).toBe('BUTTON')
    expect(button).toHaveAttribute('aria-expanded', 'false')
  })

  it('opens to both rows of cards, and folds again', () => {
    draw()
    fireEvent.click(screen.getByRole('button', { name: SHOW_NUMBERS }))
    const rows = screen.getAllByTestId('row')
    expect(rows).toHaveLength(2)
    expect(rows[0].textContent).toBe('Working Now,Agents Active,Tickets in Queue,Needs Attention')
    const hide = screen.getByRole('button', { name: HIDE_NUMBERS })
    expect(hide).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(hide)
    expect(screen.queryByTestId('row')).toBeNull()
  })

  it('draws no second row when no vital has data', () => {
    draw([])
    fireEvent.click(screen.getByRole('button', { name: SHOW_NUMBERS }))
    expect(screen.getAllByTestId('row')).toHaveLength(1)
  })
})
