/**
 * The Mission copy names no fixed team size (facts sheet, 19 Oct 2026).
 *
 * The Mission tiles on Assignments said "6–9 agents". The mission
 * planner sets no agent count: a plan has 1 to 20 tasks (MIN_TASKS / MAX_TASKS
 * in orchestrator/modules/coordination/planner.py), each task goes to one
 * best-fit agent, and several tasks may share one. The Mission button of
 * "Start something", which both styles draw (PRD-315 4.8), says "a team of agents".
 */
import { afterEach, describe, it, expect } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

import { START_TYPES, StartSomething } from '@/components/assignments/start-something'

/** "6–9 agents", "6-9 agents", "3 – 5 agents": a fixed range of agents. */
const FIXED_TEAM_SIZE = /\d+\s*[–-]\s*\d+\s+agents/

afterEach(cleanup)

describe('Mission copy', () => {
  it('describes a team of agents, not a fixed count', () => {
    const mission = START_TYPES.find((entry) => entry.id === 'mission')

    expect(mission?.desc).toContain('A team of agents')
    expect(mission?.desc).not.toMatch(FIXED_TEAM_SIZE)
  })

  it('the Mission button says a team of agents, not a fixed count', () => {
    render(<StartSomething onPick={() => {}} />)

    expect(screen.getByRole('button', { name: 'Mission' })).toHaveTextContent('A team of agents')
    expect(document.body.textContent).not.toMatch(FIXED_TEAM_SIZE)
  })
})
