/**
 * PRD-290 US-110 (§4.8) — the Classic Agent Management page, trimmed as Studio is: the head keeps Refresh and
 * New agent (a link to the New agent form, disabled for a viewer), no number cards, no Configuration tab
 * (an old `?tab=configuration` shows the Roster), cards are links to the agent's page, and Needs attention
 * is offered only above zero, with its count, and filters to the agents that cannot run.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { asPageAgent } from '@/components/agents/page/agent-page-types'
import type { PageAgent } from '@/components/agents/page/agent-page-types'
import { rosterEntries } from '@/components/agents/roster/roster-model'
import type { RosterEntry } from '@/components/agents/roster/roster-model'

const nav = vi.hoisted(() => ({ search: '' }))
const data = vi.hoisted(() => ({
  entries: [] as RosterEntry[],
  canEdit: true,
  error: null as unknown,
  refresh: vi.fn(),
}))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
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
vi.mock('react-intersection-observer', () => ({ useInView: () => [() => {}, true] }))
vi.mock('@/lib/api-client', () => ({ apiClient: { setCurrentPage: vi.fn() } }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, titleAccent, lede, actions }: { title: string; titleAccent: string; lede: string; actions: ReactNode }) => (
    <header><h1>{title} {titleAccent}</h1><p>{lede}</p>{actions}</header>
  ),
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

import { AgentManagement } from '../agent-management'

const CREDIT = "Can't run now: your AI credit ran out. Top up the AI provider account."

function agent(id: number, name: string, extra: Record<string, unknown> = {}): PageAgent {
  const value = asPageAgent({ id, name, status: 'active', ...extra })
  if (!value) throw new Error('fixture is not an agent')
  return value
}

function entriesOf(agents: PageAgent[]): RosterEntry[] {
  return rosterEntries(agents, null, { canEdit: true, role: 'editor' }, [])
}

const statusGroup = () => within(screen.getByRole('group', { name: 'Status' }))
const cardHrefs = () => screen.getAllByTestId('agent-card').map((card) => card.getAttribute('href'))

beforeEach(() => {
  nav.search = ''
  data.entries = []
  data.canEdit = true
  data.error = null
  data.refresh.mockClear()
})
afterEach(cleanup)

describe('AgentManagement (Classic)', () => {
  it('keeps the head with Refresh and New agent, a link to the New agent form, and no number cards', () => {
    render(<AgentManagement />)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Agent Management')
    expect(screen.getByRole('link', { name: /New agent/ })).toHaveAttribute('href', '/agents/new')
    fireEvent.click(screen.getByRole('button', { name: /Refresh/ }))
    expect(data.refresh).toHaveBeenCalledTimes(1)
    for (const label of ['Total Agents', 'Active Agents', 'Avg Success Rate']) expect(screen.queryByText(label)).toBeNull()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('a viewer cannot create an agent', () => {
    data.canEdit = false
    render(<AgentManagement />)
    expect(screen.queryByRole('link', { name: /New agent/ })).toBeNull()
    expect(screen.getByRole('button', { name: /New agent/ })).toBeDisabled()
  })

  it('has the Roster, Org Chart and Skills tabs, and no Configuration tab', () => {
    render(<AgentManagement />)
    expect(screen.getAllByRole('tab').map((tab) => tab.textContent)).toEqual(['Agent Roster', 'Org Chart', 'Skills'])
    expect(screen.queryByRole('tab', { name: /Configuration/ })).toBeNull()
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
  })

  it('shows the Roster for an old ?tab=configuration link, and Skills for ?tab=skills', () => {
    nav.search = 'tab=configuration'
    render(<AgentManagement />)
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    cleanup()
    nav.search = 'tab=skills'
    render(<AgentManagement />)
    expect(screen.getByTestId('body-skills')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-roster')).toBeNull()
  })

  it("makes each card a link to the agent's page", () => {
    data.entries = entriesOf([agent(4, 'Invoice Desk'), agent(9, 'Research', { status: 'paused' })])
    render(<AgentManagement />)
    expect(cardHrefs()).toEqual(['/agents/4', '/agents/9'])
  })

  it('offers no Needs attention while every agent can run', () => {
    data.entries = entriesOf([agent(4, 'Invoice Desk')])
    render(<AgentManagement />)
    expect(statusGroup().getAllByRole('button').map((button) => button.textContent)).toEqual(['All', 'Active', 'Paused'])
  })

  it('shows Needs attention with its count, and filters to the agents that cannot run', () => {
    data.entries = entriesOf([agent(4, 'Invoice Desk'), agent(5, 'Site Support', { unavailable: CREDIT })])
    render(<AgentManagement />)
    const attention = statusGroup().getByRole('button', { name: /Needs attention/ })
    expect(attention).toHaveTextContent('Needs attention1')
    fireEvent.click(attention)
    expect(cardHrefs()).toEqual(['/agents/5'])
  })
})
