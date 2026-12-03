/**
 * PRD-244 W5a — the Studio Agent Management page: in-page tabs from ?tab=, the shared bodies.
 * PRD-290 US-110 (§4.8) — trimmed: no number cards, no Configuration tab (an old `?tab=configuration` shows
 * the Roster), New agent is a link to the New agent form, a card is a link to the agent's page, and
 * Needs attention is offered only above zero, with its count, and filters to the agents that cannot run.
 */
import type { ReactNode } from 'react'
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, cleanup, fireEvent, within } from '@testing-library/react'

import { asPageAgent } from '@/components/agents/page/agent-page-types'
import type { PageAgent } from '@/components/agents/page/agent-page-types'
import { rosterEntries } from '@/components/agents/roster/roster-model'
import type { RosterEntry } from '@/components/agents/roster/roster-model'

const nav = vi.hoisted(() => ({ replace: vi.fn(), search: '' }))
const data = vi.hoisted(() => ({
  entries: [] as RosterEntry[],
  canEdit: true,
  error: null as unknown,
  refresh: vi.fn(),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: nav.replace, push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(nav.search),
}))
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
vi.mock('@/components/agents/roster/use-roster-data', () => ({
  useRosterData: () => ({
    entries: data.entries, loading: false, fetching: false, error: data.error, canEdit: data.canEdit, refresh: data.refresh,
  }),
}))
vi.mock('@/components/agents/runtime-section', () => ({
  runtimeBadge: () => null,
  runtimeFieldsFromConfiguration: () => ({ runtime: 'api' }),
  useCliAvailability: () => null,
}))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/components/shared', () => ({
  PremiumIcon: () => <span data-testid="icon" />,
  StatusBadge: ({ children }: { children: ReactNode }) => <span>{children}</span>,
}))
vi.mock('@/hooks/use-view-mode', () => ({ useViewMode: () => ['grid', vi.fn()] }))
vi.mock('@/components/shared/search-input', () => ({ SearchInput: () => <input aria-label="Search" /> }))
vi.mock('@/components/agents/org-chart-tab', () => ({ OrgChartTab: () => <div data-testid="body-org-chart" /> }))
vi.mock('@/components/agents/skills/workspace-skills-tab', () => ({ WorkspaceSkillsTab: () => <div data-testid="body-skills" /> }))

import { AgentManagementStudio } from '@/components/agents/studio/agent-management-studio'

const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account."

function agent(id: number, name: string, extra: Record<string, unknown> = {}): PageAgent {
  const value = asPageAgent({ id, name, status: 'active', ...extra })
  if (!value) throw new Error('fixture is not an agent')
  return value
}

function entriesOf(agents: PageAgent[]): RosterEntry[] {
  return rosterEntries(agents, null, { canEdit: true, role: 'editor' }, [])
}

const pill = (name: RegExp) => within(screen.getByRole('group', { name: 'Status' })).getByRole('button', { name })
const cardHrefs = () => screen.getAllByTestId('agent-card').map((card) => card.getAttribute('href'))

beforeEach(() => {
  nav.replace.mockClear()
  nav.search = ''
  data.entries = []
  data.canEdit = true
  data.error = null
  data.refresh.mockClear()
})
afterEach(cleanup)

describe('AgentManagementStudio', () => {
  it('renders the head, three in-page tabs and the roster by default, with no number cards', () => {
    const { container } = render(<AgentManagementStudio />)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Agent Management')
    expect(screen.getByText('Workforce · Roster · 0 agents')).toBeInTheDocument()
    const tabs = Array.from(container.querySelectorAll('nav.cc-tabs button.cc-tab')).map((tab) => tab.textContent)
    expect(tabs).toEqual(['Roster', 'Org Chart', 'Skills'])
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    expect(container.querySelector('.cc-stats')).toBeNull()
    expect(screen.queryByLabelText('Agent statistics')).toBeNull()
  })

  it('reads ?tab= for the body and writes it back on click', () => {
    nav.search = 'tab=org-chart'
    render(<AgentManagementStudio />)
    expect(screen.getByTestId('body-org-chart')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-roster')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Skills' }))
    expect(nav.replace).toHaveBeenCalledWith('/agents?tab=skills')
  })

  it('shows the Roster for an old ?tab=configuration link, and offers no Configuration tab', () => {
    nav.search = 'tab=configuration'
    render(<AgentManagementStudio />)
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Configuration' })).toBeNull()
    expect(screen.getByText('Workforce · Roster · 0 agents')).toBeInTheDocument()
  })

  it('counts the agents on the head and the tab, and each card is a link to its page', () => {
    data.entries = entriesOf([agent(1, 'Invoice Desk'), agent(2, 'Research', { status: 'paused' })])
    render(<AgentManagementStudio />)
    expect(screen.getByText('Workforce · Roster · 2 agents')).toBeInTheDocument()
    expect(cardHrefs()).toEqual(['/agents/1', '/agents/2'])
  })

  it('New agent is a link to the New agent form', () => {
    render(<AgentManagementStudio />)
    expect(screen.getByRole('link', { name: /New agent/ })).toHaveAttribute('href', '/agents/new')
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('a viewer cannot create an agent', () => {
    data.canEdit = false
    render(<AgentManagementStudio />)
    expect(screen.queryByRole('link', { name: /New agent/ })).toBeNull()
    expect(screen.getByRole('button', { name: /New agent/ })).toBeDisabled()
  })

  it('offers no Needs attention while every agent can run', () => {
    data.entries = entriesOf([agent(1, 'Invoice Desk'), agent(2, 'Research', { status: 'paused' })])
    render(<AgentManagementStudio />)
    expect(screen.queryByRole('button', { name: /Needs attention/ })).toBeNull()
    expect(pill(/^Active/)).toHaveTextContent('Active1')
    expect(pill(/^Paused/)).toHaveTextContent('Paused1')
  })

  it('shows Needs attention with its count, and filters to the agents that cannot run', () => {
    data.entries = entriesOf([
      agent(1, 'Invoice Desk'),
      agent(2, 'Site Support', { unavailable: CREDIT }),
      agent(3, 'Ledger Check', { status: 'inactive', unavailable: CREDIT }),
    ])
    render(<AgentManagementStudio />)
    expect(pill(/Needs attention/)).toHaveTextContent('Needs attention2')
    expect(cardHrefs()).toEqual(['/agents/1', '/agents/2', '/agents/3'])
    fireEvent.click(pill(/Needs attention/))
    expect(pill(/Needs attention/)).toHaveAttribute('aria-pressed', 'true')
    expect(cardHrefs()).toEqual(['/agents/2', '/agents/3'])
    fireEvent.click(pill(/^All/))
    expect(cardHrefs()).toHaveLength(3)
  })

  it('Refresh reads the agents again', () => {
    render(<AgentManagementStudio />)
    fireEvent.click(screen.getByRole('button', { name: /Refresh/ }))
    expect(data.refresh).toHaveBeenCalledTimes(1)
  })
})
