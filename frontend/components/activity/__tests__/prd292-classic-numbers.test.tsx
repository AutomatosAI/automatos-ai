/**
 * PRD-292 §4.5 (US-201, D4) — Classic's two rows of number cards fold to the first, the four workforce numbers.
 * Open by default; the button says what pressing does and carries `aria-expanded`.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { StatItem } from '@/components/shared/stats-bar'

vi.mock('@/components/shared/stats-bar', () => ({
  StatsBar: ({ stats }: { stats: StatItem[] }) => <div data-testid="row">{stats.map((s) => s.label).join(',')}</div>,
}))

import { ClassicNumbers, HIDE_NUMBERS, SHOW_NUMBERS } from '../classic-numbers'

const item = (label: string): StatItem => ({ label, value: 1 }) as StatItem
const WORKFORCE = ['Working Now', 'Agents Active', 'Tasks in Queue', 'Needs Attention'].map(item)
const VITALS = ['Activation', 'Mission success rate'].map(item)

afterEach(() => {
  cleanup()
  localStorage.clear()
})

describe("Classic's numbers fold", () => {
  it('opens with both rows and a Hide button that says it is expanded', () => {
    render(<ClassicNumbers workforce={WORKFORCE} vitals={VITALS} />)
    expect(screen.getAllByTestId('row')).toHaveLength(2)
    const button = screen.getByRole('button', { name: HIDE_NUMBERS })
    expect(button.tagName).toBe('BUTTON')
    expect(button).toHaveAttribute('aria-expanded', 'true')
  })

  it('folds to the four workforce numbers, and opens again', () => {
    render(<ClassicNumbers workforce={WORKFORCE} vitals={VITALS} />)
    fireEvent.click(screen.getByRole('button', { name: HIDE_NUMBERS }))
    const rows = screen.getAllByTestId('row')
    expect(rows).toHaveLength(1)
    expect(rows[0].textContent).toBe('Working Now,Agents Active,Tasks in Queue,Needs Attention')
    const show = screen.getByRole('button', { name: SHOW_NUMBERS })
    expect(show).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(show)
    expect(screen.getAllByTestId('row')).toHaveLength(2)
  })
})
