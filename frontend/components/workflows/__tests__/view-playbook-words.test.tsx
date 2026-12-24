/**
 * PRD-315 8.4: a Playbook's details call it a Playbook with steps, never a workflow or a recipe, and count how often
 * the Marketplace's one was added.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ViewPlaybookModal } from '../view-playbook-modal'

const DIGEST = {
  id: 7,
  name: 'Weekly digest',
  description: 'Sums up the week.',
  created_by: 'Ada',
  version: '1.0.0',
  install_count: 12,
  steps: [{ order: 1, prompt_template: 'Summarise the week.', agent_id: 3 }],
}

/** Words the same dialog used for a Playbook and for adding one. */
const OTHER_WORDS = /workflow|recipe|\binstalls?\b/i

const opened = (playbook: Record<string, unknown>) =>
  render(<ViewPlaybookModal open onClose={() => {}} onExecute={() => {}} recipe={playbook} />).container

afterEach(cleanup)

describe("a Playbook's details", () => {
  it.each([
    ['in the workspace', { ...DIGEST, owner_type: 'workspace' }],
    ['in the workspace with no steps', { ...DIGEST, owner_type: 'workspace', steps: [] }],
    ['in the Marketplace', { ...DIGEST, owner_type: 'marketplace' }],
  ])('uses one word for it %s', (_where, playbook) => {
    const page = opened(playbook)
    expect(page.textContent).toContain('Weekly digest')
    expect(page.textContent).not.toMatch(OTHER_WORDS)
  })

  it('says why a Playbook with no steps cannot run', () => {
    opened({ ...DIGEST, owner_type: 'workspace', steps: [] })
    expect(screen.getByRole('button', { name: 'Run' })).toHaveAttribute('title', 'This playbook needs steps to run')
    expect(screen.getByText('No steps yet.')).toBeInTheDocument()
  })

  it('counts how often a Marketplace Playbook was added, and invents no figure for one with no runs', () => {
    opened({ ...DIGEST, owner_type: 'marketplace' })
    expect(screen.getByTestId('playbook-figures')).toHaveTextContent('People Using It12times added to a workspace')
    expect(screen.queryByText('Success Rate')).toBeNull()
    expect(screen.queryByText('Quality')).toBeNull()
  })

  it('says how its runs went once they are measured', () => {
    opened({ ...DIGEST, owner_type: 'marketplace', success_rate: 0, quality_score: 0.82 })
    const figures = screen.getByTestId('playbook-figures')
    expect(figures).toHaveTextContent('Success Rate0%of its runs')
    expect(figures).toHaveTextContent('Quality82Excellent')
  })
})

describe("a stopped timer in a Playbook's details (PRD-319 US-105)", () => {
  const timer = { type: 'cron', cron_expression: '0 9 * * *', timezone: Intl.DateTimeFormat().resolvedOptions().timeZone }

  it.each([
    ['held', 'Held', 'Held: the last 3 runs failed. Run it now; if it works, the timer starts again.'],
    ['unpaid', 'Unpaid', 'Unpaid: scheduled work is not running. Add your own AI key in Settings > Models.'],
  ])('says it is %s, and why', (schedule_state, word, schedule_note) => {
    const page = opened({ ...DIGEST, schedule_config: timer, schedule_state, schedule_note })
    expect(page.textContent).toContain(`${word} · Every day at 09:00`)
    expect(screen.getByText(schedule_note)).toBeInTheDocument()
  })

  it('says a switched-off one is off', () => {
    const page = opened({ ...DIGEST, schedule_config: timer, schedule_state: 'off' })
    expect(page.textContent).toContain('Off · Every day at 09:00')
  })
})
