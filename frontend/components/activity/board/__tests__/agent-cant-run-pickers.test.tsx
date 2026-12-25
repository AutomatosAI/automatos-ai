/**
 * F244 (night 7) — the new card's agent picker says which agents can't run before a card goes to one.
 *
 * All eight agents read as working while every run failed for the AI credit, so the
 * owner found the one that still worked by giving #0172 to each in turn. The new card's
 * agent picker says "Can't run now", with why. Each agent stands there with its own icon.
 */
import { describe, it, expect, vi } from 'vitest'
import { render, screen } from '@testing-library/react'

vi.mock('@/components/shared/premium-icon', () => ({
  PremiumIcon: ({ name }: { name: string | null }) => <span data-testid="agent-icon">{name ?? 'no icon'}</span>,
}))

import { AgentOption } from '../create-task-steps'

const OUT = "Can't run now: your AI credit ran out. Top up the AI provider account, or give the card to a "
  + 'CLI session agent.'

describe("the new card's agent picker (F244)", () => {
  it("says it beside the agent's name", () => {
    render(<AgentOption agent={{ name: 'Shopify Support Agent', unavailable: OUT }} />)
    expect(screen.getByText("· Can't run now: your AI credit ran out")).toBeInTheDocument()
    expect(screen.getByTitle(OUT)).toBeInTheDocument()
  })

  it('shows only the name for an agent that can run', () => {
    render(<AgentOption agent={{ name: 'Analyst', unavailable: null }} />)
    expect(screen.getByText('Analyst')).toBeInTheDocument()
    expect(screen.queryByText(/Can't run/)).not.toBeInTheDocument()
  })

  it("shows the agent's icon, which the agents list carries as premium_icon", () => {
    render(<AgentOption agent={{ name: 'Words', premium_icon: 'pen' }} />)
    expect(screen.getByTestId('agent-icon')).toHaveTextContent('pen')
  })
})
