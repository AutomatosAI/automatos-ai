/**
 * PRD-291 US-110 (§4.8) — the Roster: each card and each list row is a link to the agent's page, with no
 * "⋮" menu and no popup; the status reads Active, Paused or Error, with the reason sentence leading the
 * subtitle; a pinned agent carries the pin mark; the status pill filters; loading and empty still draw.
 */
import type { ReactNode } from 'react'
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('next/link', async () => {
  const { forwardRef } = await import('react')
  return {
    default: forwardRef<HTMLAnchorElement, { href: string; children: ReactNode }>(function Link({ href, children, ...rest }, ref) {
      return <a ref={ref} href={href} {...rest}>{children}</a>
    }),
  }
})
vi.mock('framer-motion', () => ({
  motion: { div: ({ children, className }: { children?: ReactNode; className?: string }) => <div className={className}>{children}</div> },
}))
vi.mock('@/components/agents/runtime-section', () => ({
  runtimeBadge: () => null,
  runtimeFieldsFromConfiguration: () => ({ runtime: 'api' }),
  useCliAvailability: () => null,
}))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/components/shared', () => ({
  PremiumIcon: () => <span data-testid="icon" />,
  StatusBadge: ({ children, className }: { children: ReactNode; className?: string }) => <span className={className}>{children}</span>,
}))

import { AgentRoster } from '../agent-roster'
import { asPageAgent } from '../page/agent-page-types'
import type { PageAgent } from '../page/agent-page-types'
import { rosterEntries } from '../roster/roster-model'
import type { RosterFilter } from '../roster/roster-model'
import type { ViewMode } from '@/hooks/use-view-mode'

const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account."

function agent(id: number, name: string, extra: Record<string, unknown> = {}): PageAgent {
  const value = asPageAgent({ id, name, status: 'active', ...extra })
  if (!value) throw new Error('fixture is not an agent')
  return value
}

const ENTRIES = rosterEntries(
  [agent(12, 'Invoice Desk'), agent(13, 'Research', { status: 'paused' }), agent(14, 'Site Support', { unavailable: CREDIT })],
  null,
  { canEdit: true, role: 'editor' },
  [12],
)

function draw(view: ViewMode, statusFilter: RosterFilter = 'all', searchTerm = '', loading = false) {
  return render(<AgentRoster entries={ENTRIES} loading={loading} searchTerm={searchTerm} statusFilter={statusFilter} viewMode={view} />)
}

afterEach(cleanup)

describe.each<ViewMode>(['grid', 'list'])('the Roster in %s view', (view) => {
  it("makes each agent a link to the agent's page", () => {
    draw(view)
    const cards = screen.getAllByTestId('agent-card')
    expect(cards.map((card) => card.tagName)).toEqual(['A', 'A', 'A'])
    expect(cards.map((card) => card.getAttribute('href'))).toEqual(['/agents/12', '/agents/13', '/agents/14'])
    expect(screen.getByRole('link', { name: /^Invoice Desk, Active/ })).toHaveAttribute('href', '/agents/12')
  })

  it('has no card menu and no popup', () => {
    draw(view)
    for (const word of ['View Details', 'Configure', 'Pin to Chat', 'Pause Agent', 'Delete']) {
      expect(screen.queryByText(word)).toBeNull()
    }
    expect(screen.queryByRole('button')).toBeNull()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it("reads Active, Paused and Error, with the reason leading the subtitle", () => {
    draw(view)
    expect(screen.getAllByTestId('roster-status').map((status) => status.textContent)).toEqual(['Active', 'Paused', 'Error'])
    const support = screen.getAllByTestId('agent-card')[2]
    expect(within(support).getByTestId('roster-reason')).toHaveTextContent("Can't run now: your AI credit ran out")
    expect(screen.getAllByTestId('roster-reason')).toHaveLength(1)
  })

  it('marks the pinned agent, and only it', () => {
    draw(view)
    const [desk, research] = screen.getAllByTestId('agent-card')
    expect(within(desk).getByRole('img', { name: 'Pinned to Chat' })).toBeInTheDocument()
    expect(within(research).queryByTestId('roster-pin')).toBeNull()
    expect(screen.getAllByTestId('roster-pin')).toHaveLength(1)
  })

  it('shows only the agents that need attention under that pill', () => {
    draw(view, 'attention')
    expect(screen.getAllByTestId('agent-card').map((card) => card.getAttribute('href'))).toEqual(['/agents/14'])
  })

  it('shows the empty state when nothing matches, and the loading state while loading', () => {
    draw(view, 'all', 'payroll')
    expect(screen.queryAllByTestId('agent-card')).toHaveLength(0)
    expect(screen.getByText('No agents found')).toBeInTheDocument()
    cleanup()
    draw(view, 'all', '', true)
    expect(screen.getByTestId('roster-loading')).toBeInTheDocument()
    expect(screen.queryAllByTestId('agent-card')).toHaveLength(0)
  })
})

describe('Roster grid card model badge truncation', () => {
  it('truncates long model identifiers within card boundaries', () => {
    const entries = rosterEntries(
      [agent(21, 'Incident Commander', {
        agent_model_config: { provider: 'bedrock', model_id: 'eu.anthropic.claude-sonnet-4-5-20250929-v1:0' },
      })],
      null,
      { canEdit: true, role: 'editor' },
      [],
    )
    render(<AgentRoster entries={entries} loading={false} searchTerm="" statusFilter="all" viewMode="grid" />)
    const card = screen.getByTestId('agent-card')
    expect(card).toHaveClass('min-w-0', 'overflow-hidden')
    const modelText = within(card).getByText('eu.anthropic.claude-sonnet-4-5-20250929-v1:0')
    expect(modelText).toHaveClass('truncate')
    expect(modelText).toHaveAttribute('title', 'eu.anthropic.claude-sonnet-4-5-20250929-v1:0')
    expect(modelText.parentElement).toHaveClass('min-w-0', 'max-w-full')
    expect(modelText.parentElement?.parentElement).toHaveClass('min-w-0')
  })
})
