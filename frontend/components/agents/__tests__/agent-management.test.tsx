/**
 * PRD-291 US-110 (§4.8) — the Classic Agent Management page, trimmed as Studio is: the head keeps Refresh and
 * New agent (a link to the New agent form, disabled for a viewer), no number cards, no Configuration tab,
 * cards are links to the agent's page, and Needs attention is offered only above zero, with its count, and
 * filters to the agents that cannot run.
 * PRD-291 US-204, US-206 (§4.10, O2) — the Roster, Org Chart and Skills are pages at their own addresses under one
 * head (AgentsClassicFrame). The row of links to them is drawn only where the chrome on screen does not draw the
 * menu's sub-entries; where it is, each is a link to its address and the current page is marked.
 */
import type { ReactNode } from 'react'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { asPageAgent } from '@/components/agents/page/agent-page-types'
import type { PageAgent } from '@/components/agents/page/agent-page-types'
import { rosterEntries } from '@/components/agents/roster/roster-model'
import type { RosterEntry } from '@/components/agents/roster/roster-model'

const nav = vi.hoisted(() => ({ search: '' }))
const chrome = vi.hoisted(() => ({ subEntriesDrawn: true }))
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
  PageHeader: ({ eyebrow, title, titleAccent, lede, actions }: {
    eyebrow: string; title: string; titleAccent: string; lede: string; actions: ReactNode
  }) => (
    <header><p>{eyebrow}</p><h1>{title} {titleAccent}</h1><p>{lede}</p>{actions}</header>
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
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => chrome.subEntriesDrawn }))

import { AgentManagement, AgentsClassicFrame } from '../agent-management'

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
  chrome.subEntriesDrawn = true
  data.entries = []
  data.canEdit = true
  data.error = null
  data.refresh.mockClear()
})
afterEach(cleanup)

describe('AgentManagement (Classic)', () => {
  it('keeps the head with Refresh and New agent, a link to the New agent form, and no number cards', () => {
    render(<AgentManagement />)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(/^Roster$/)
    expect(screen.getByText('Agent Management')).toBeInTheDocument()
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

  it('draws the Roster only, with Grid or List in its toolbar, and no other page body', () => {
    render(<AgentManagement />)
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    expect(screen.queryByTestId('body-org-chart')).toBeNull()
    expect(screen.queryByTestId('body-skills')).toBeNull()
    expect(screen.getByRole('button', { name: 'Grid view' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'List view' })).toBeInTheDocument()
  })

  it('draws no row of tabs where the menu draws the sub-entries', () => {
    render(<AgentManagement />)
    expect(screen.queryByRole('navigation', { name: 'Agent Management sections' })).toBeNull()
    expect(screen.queryAllByRole('tab')).toEqual([])
  })

  it('draws three links to the pages, the Roster marked, under a theme whose frame does not draw them', () => {
    chrome.subEntriesDrawn = false
    render(<AgentManagement />)
    const row = within(screen.getByRole('navigation', { name: 'Agent Management sections' }))
    const links = row.getAllByRole('link')
    expect(links.map((link) => [link.getAttribute('aria-label'), link.getAttribute('href')])).toEqual([
      ['Roster', '/agents'], ['Org Chart', '/agents/org-chart'], ['Skills', '/agents/skills'],
    ])
    expect(links.map((link) => link.getAttribute('aria-current'))).toEqual(['page', null, null])
    expect(row.queryByRole('link', { name: /Configuration/ })).toBeNull()
  })

  it('ignores an old ?tab= itself: the page decides the body, and the address replaces the link', () => {
    nav.search = 'tab=skills'
    render(<AgentManagement />)
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    expect(screen.queryByTestId('body-skills')).toBeNull()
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

describe('AgentsClassicFrame, the head Org Chart and Skills share with the Roster', () => {
  it.each([
    ['org-chart', 'Org Chart'],
    ['skills', 'Skills'],
  ] as const)('draws %s under its own name, with none of the Roster controls', (section, label) => {
    render(<AgentsClassicFrame section={section}><div data-testid="own-body" /></AgentsClassicFrame>)
    expect(screen.getByRole('heading', { level: 1, name: label })).toBeInTheDocument()
    expect(screen.getByTestId('own-body')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-roster')).toBeNull()
    expect(screen.queryByRole('button', { name: /Refresh/ })).toBeNull()
    expect(screen.queryByRole('link', { name: /New agent/ })).toBeNull()
    expect(screen.queryByRole('group', { name: 'Status' })).toBeNull()
  })

  it.each([
    ['org-chart', 'Org Chart'],
    ['skills', 'Skills'],
  ] as const)('marks %s in the row of links where the row is drawn', (section, label) => {
    chrome.subEntriesDrawn = false
    render(<AgentsClassicFrame section={section}><div /></AgentsClassicFrame>)
    const row = within(screen.getByRole('navigation', { name: 'Agent Management sections' }))
    const links = row.getAllByRole('link')
    expect(links.map((link) => link.getAttribute('href'))).toEqual(['/agents', '/agents/org-chart', '/agents/skills'])
    const current = links.filter((link) => link.getAttribute('aria-current') === 'page')
    expect(current.map((link) => link.getAttribute('aria-label'))).toEqual([label])
  })

  it('draws no row where the menu draws the sub-entries', () => {
    render(<AgentsClassicFrame section="org-chart"><div /></AgentsClassicFrame>)
    expect(screen.queryByRole('navigation', { name: 'Agent Management sections' })).toBeNull()
  })
})
