/**
 * PRD-291 US-110 (§4.8) — the Roster: each card and each list row is a link to the agent's page, with no
 * "⋮" menu and no popup; the status reads Active, Paused or Error, with the reason sentence leading the
 * subtitle; a pinned agent carries the pin mark; the status pill filters; loading and empty still draw.
 * PRD-315 4.14: a card and a row say what the agent has, and leave out what it has none of.
 */
import type { ReactNode } from 'react'
import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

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

describe.each<ViewMode>(['grid', 'list'])('what an agent has done, in %s view (PRD-315 4.14)', (view) => {
  const NOW = new Date('2026-06-10T12:00:00Z')

  function drawOne(extra: Record<string, unknown> = {}) {
    const entries = rosterEntries([agent(31, 'Ledger Check', extra)], null, { canEdit: true, role: 'editor' }, [])
    render(<AgentRoster entries={entries} loading={false} searchTerm="" statusFilter="all" viewMode={view} />)
    return screen.getByTestId('agent-card')
  }

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['Date'] })
    vi.setSystemTime(NOW)
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('leaves out everything a new agent has none of', () => {
    const card = drawOne({ performance_metrics: { success_rate: 0, tasks_completed: 0 }, created_at: '2026-06-01T09:00:00Z' })
    expect(card).toHaveTextContent('Ledger Check')
    expect(card).toHaveTextContent('Active')
    expect(card).toHaveTextContent('Default model')
    expect(card.textContent).not.toMatch(/\d|N\/A|Success|Tasks|Capabilities|No capabilities|Created|Ran/i)
    for (const part of ['roster-facts', 'roster-last-run', 'roster-capabilities']) {
      expect(within(card).queryByTestId(part)).toBeNull()
    }
  })

  it('says when it last ran, with the full time on hover', () => {
    const card = drawOne({ performance_metrics: { last_task_at: '2026-06-10T10:00:00+00:00' } })
    const lastRun = within(card).getByTestId('roster-last-run')
    expect(lastRun).toHaveTextContent('Ran 2h ago')
    expect(lastRun).toHaveAttribute('datetime', '2026-06-10T10:00:00.000Z')
    expect(lastRun.getAttribute('title')).toMatch(/^Last run: /)
  })

  it('counts its tasks, one as one', () => {
    expect(drawOne({ performance_metrics: { tasks_completed: 12 } })).toHaveTextContent('12 tickets')
    cleanup()
    expect(drawOne({ performance_metrics: { tasks_completed: 1 } }).textContent).toMatch(/1 ticket(?!s)/)
  })
})

describe('what an agent has, on its card (PRD-315 4.14)', () => {
  function drawCard(extra: Record<string, unknown>) {
    const entries = rosterEntries([agent(32, 'Ledger Check', extra)], null, { canEdit: true, role: 'editor' }, [])
    render(<AgentRoster entries={entries} loading={false} searchTerm="" statusFilter="all" viewMode="grid" />)
    return screen.getByTestId('agent-card')
  }

  it('shows its success rate and its team', () => {
    const card = drawCard({ performance_metrics: { success_rate: 0.96, tasks_completed: 12 }, team: 'Finance' })
    expect(within(card).getByTestId('roster-facts')).toHaveTextContent('96% success')
    expect(within(card).getByText('Finance')).toBeInTheDocument()
  })

  it('shows its tools and skills on one row, and names the rest on hover', () => {
    const card = drawCard({
      tools: [{ id: 41, name: 'SLACK' }],
      skills: [{ id: 1, name: 'Invoices' }, { id: 2, name: 'Contracts' }, { id: 3, name: 'Payroll' }],
      plugins: [{ plugin_id: 'p-1', name: 'Bookkeeping' }],
    })
    const row = within(card).getByTestId('roster-capabilities')
    expect(within(row).getByTitle('SLACK')).toBeInTheDocument()
    expect(within(row).getByText('Invoices')).toBeInTheDocument()
    expect(within(row).getByText('Contracts')).toBeInTheDocument()
    expect(within(row).queryByText('Payroll')).toBeNull()
    expect(within(row).getByText('+2 more')).toHaveAttribute('title', 'Payroll, Bookkeeping')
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
