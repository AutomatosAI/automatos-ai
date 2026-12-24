/**
 * PRD-315 2.17: a finished Mission says what it used against its estimate, and nothing about what may happen to it.
 * One that is running or paused keeps its warnings.
 */
import { describe, expect, it, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

import { MissionBudgetBar } from '../mission-budget-bar'

const OVER = { tokensUsed: 420_000, tokenBudgetEstimate: 175_000 } as const
const WARNINGS = /may be paused|Budget critical|above 50%|Budget exceeded/

describe('MissionBudgetBar on a finished Mission', () => {
  it.each(['completed', 'cancelled', 'failed'])('a %s one says only what it used of its estimate', (state) => {
    const { container } = render(<MissionBudgetBar {...OVER} missionState={state} />)
    expect(screen.getByText('Tokens used')).toBeInTheDocument()
    expect(container).toHaveTextContent('420,000 of an estimated 175,000 (240%)')
    expect(container).not.toHaveTextContent(WARNINGS)
    expect(container.querySelector('.text-destructive, .bg-destructive, .animate-pulse')).toBeNull()
  })

  it.each(['completed', 'cancelled'])('a %s one offers no Resume', (state) => {
    render(<MissionBudgetBar {...OVER} missionState={state} onResume={vi.fn()} />)
    expect(screen.queryByRole('button')).toBeNull()
  })

  it.each(['running', 'completed'])('a %s one names no price: its tokens may have cost nothing', (state) => {
    const { container } = render(<MissionBudgetBar {...OVER} missionState={state} />)
    expect(container).toHaveTextContent('420,000')
    expect(container).not.toHaveTextContent('$')
  })

  it('a running one past its estimate still warns that it may be paused', () => {
    const { container } = render(<MissionBudgetBar {...OVER} missionState="running" />)
    expect(container).toHaveTextContent('may be paused')
    expect(screen.getByText('Token Budget')).toBeInTheDocument()
  })
})
