/**
 * PRD-244 W5a — the Studio Agent Management page.
 * PRD-291 US-110 (§4.8) — trimmed: no number cards, no Configuration tab, New agent is a link to the New agent
 * form, a card is a link to the agent's page, and Needs attention is offered only above zero, with its count, and
 * filters to the agents that cannot run.
 * PRD-291 US-204, US-206 (§4.10, O2) — the Roster, Org Chart and Skills are pages at their own addresses under one
 * head (AgentsStudioFrame). The row of links to them is drawn only where the chrome on screen does not draw the
 * menu's sub-entries; where it is, each is a link to its address and the current page is marked.
 */
import type { ReactNode } from 'react'
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, screen, cleanup, fireEvent, within } from '@testing-library/react'

import { asPageAgent } from '@/components/agents/page/agent-page-types'
import type { PageAgent } from '@/components/agents/page/agent-page-types'
import { rosterEntries } from '@/components/agents/roster/roster-model'
import type { RosterEntry } from '@/components/agents/roster/roster-model'

const nav = vi.hoisted(() => ({ replace: vi.fn(), search: '' }))
const chrome = vi.hoisted(() => ({ subEntriesDrawn: true }))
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
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => chrome.subEntriesDrawn }))

import { AgentManagementStudio, AgentsStudioFrame } from '@/components/agents/studio/agent-management-studio'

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
  chrome.subEntriesDrawn = true
  data.entries = []
  data.canEdit = true
  data.error = null
  data.refresh.mockClear()
})
afterEach(cleanup)

const sectionLinks = (container: HTMLElement) =>
  Array.from(container.querySelectorAll('nav.cc-tabs a.cc-tab')).map((link) => ({
    text: link.textContent,
    href: link.getAttribute('href'),
    current: link.getAttribute('aria-current'),
  }))

describe('AgentManagementStudio', () => {
  it('renders the head and the Roster only, with no number cards and no other page body', () => {
    const { container } = render(<AgentManagementStudio />)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Agent Management')
    expect(screen.getByText('Workforce · Roster · 0 agents')).toBeInTheDocument()
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    expect(screen.queryByTestId('body-org-chart')).toBeNull()
    expect(screen.queryByTestId('body-skills')).toBeNull()
    expect(container.querySelector('.cc-stats')).toBeNull()
    expect(screen.queryByLabelText('Agent statistics')).toBeNull()
  })

  it('draws no row of tabs where the menu draws the sub-entries', () => {
    const { container } = render(<AgentManagementStudio />)
    expect(container.querySelector('nav.cc-tabs')).toBeNull()
    expect(screen.queryByRole('navigation', { name: 'Agent Management sections' })).toBeNull()
  })

  it('draws three links to the pages, the Roster marked, under a theme whose frame does not draw them', () => {
    chrome.subEntriesDrawn = false
    data.entries = entriesOf([agent(1, 'Invoice Desk'), agent(2, 'Research')])
    const { container } = render(<AgentManagementStudio />)
    expect(sectionLinks(container)).toEqual([
      { text: 'Roster2', href: '/agents', current: 'page' },
      { text: 'Org Chart', href: '/agents/org-chart', current: null },
      { text: 'Skills', href: '/agents/skills', current: null },
    ])
    expect(container.querySelector('nav.cc-tabs button')).toBeNull()
    expect(screen.queryByRole('link', { name: 'Configuration' })).toBeNull()
  })

  it('ignores an old ?tab= itself: the page decides the body, and the address replaces the link', () => {
    nav.search = 'tab=org-chart'
    render(<AgentManagementStudio />)
    expect(screen.getByTestId('agent-roster')).toBeInTheDocument()
    expect(screen.queryByTestId('body-org-chart')).toBeNull()
    expect(nav.replace).not.toHaveBeenCalled()
  })

  it('counts the agents on the head, and each card is a link to its page', () => {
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

describe('AgentsStudioFrame, the head Org Chart and Skills share with the Roster', () => {
  it.each([
    ['org-chart', 'Org Chart'],
    ['skills', 'Skills'],
  ] as const)('draws %s under the Agent Management head, with none of the Roster controls', (section, label) => {
    render(<AgentsStudioFrame section={section}><div data-testid="own-body" /></AgentsStudioFrame>)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Agent Management')
    expect(screen.getByText(`Workforce · ${label}`)).toBeInTheDocument()
    expect(screen.getByTestId('own-body')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-roster')).toBeNull()
    expect(screen.queryByRole('button', { name: /Refresh/ })).toBeNull()
    expect(screen.queryByRole('link', { name: /New agent/ })).toBeNull()
    expect(screen.queryByRole('group', { name: 'Status' })).toBeNull()
  })

  it.each([
    ['org-chart', 'Org Chart'],
    ['skills', 'Skills'],
  ] as const)('marks %s in the row of links where the row is drawn, with no count on the Roster', (section, label) => {
    chrome.subEntriesDrawn = false
    const { container } = render(<AgentsStudioFrame section={section}><div /></AgentsStudioFrame>)
    const links = sectionLinks(container)
    expect(links.map((link) => link.href)).toEqual(['/agents', '/agents/org-chart', '/agents/skills'])
    expect(links.filter((link) => link.current === 'page').map((link) => link.text)).toEqual([label])
    expect(links[0].text).toBe('Roster')
  })

  it('draws no row where the menu draws the sub-entries', () => {
    const { container } = render(<AgentsStudioFrame section="skills"><div /></AgentsStudioFrame>)
    expect(container.querySelector('nav.cc-tabs')).toBeNull()
  })
})
