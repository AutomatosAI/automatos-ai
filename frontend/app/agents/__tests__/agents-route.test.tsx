/**
 * PRD-246 US-007 — the route forks on the STYLE axis alone: the Studio style
 * renders the Studio surface at every width (it has a compact form now), the
 * Classic style renders the classic one. Width informs layout inside a
 * component, never which component.
 *
 * PRD-291 US-101 — an old link to one agent is sent to the agent page before the Roster renders.
 * PRD-291 US-204 — an old `?tab=` link is sent to its page's address the same way; an agent link wins.
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'

const state = vi.hoisted(() => ({ tabletOrBelow: false, studio: true, search: '', replace: vi.fn() }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => state.tabletOrBelow }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => state.studio }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: state.replace, push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(state.search),
}))
vi.mock('@/components/layout/main-layout', () => ({ MainLayout: ({ children }: { children: React.ReactNode }) => <div>{children}</div> }))
vi.mock('@/components/agents/studio/agent-management-studio', () => ({ AgentManagementStudio: () => <div data-testid="studio" /> }))
vi.mock('@/components/agents/agent-management', () => ({ AgentManagement: () => <div data-testid="classic" /> }))

import AgentsPage from '@/app/agents/page'

afterEach(() => {
  cleanup()
  state.tabletOrBelow = false
  state.studio = true
  state.search = ''
  state.replace.mockClear()
})

describe('Agents route', () => {
  it('Studio desktop → the Studio page', () => {
    render(<AgentsPage />)
    expect(screen.getByTestId('studio')).toBeInTheDocument()
    expect(screen.queryByTestId('classic')).toBeNull()
  })
  it('Classic desktop → the classic page, never the Studio one', () => {
    state.studio = false
    render(<AgentsPage />)
    expect(screen.getByTestId('classic')).toBeInTheDocument()
    expect(screen.queryByTestId('studio')).toBeNull()
  })
  it('the Studio style renders the Studio surface at phone width too (PRD-246 US-007)', () => {
    state.tabletOrBelow = true
    render(<AgentsPage />)
    expect(screen.getByTestId('studio')).toBeInTheDocument()
    expect(screen.queryByTestId('classic')).toBeNull()
  })
})

describe('Old links to one agent (PRD-291 US-101)', () => {
  it.each([
    ['agent=12', '/agents/12'],
    ['agent=12&panel=reports', '/agents/12/activity'],
    ['agent=12&tab=heartbeat', '/agents/12/heartbeat'],
    ['agent_id=31', '/agents/31'],
  ])('?%s is replaced by %s, with no Roster drawn', (search, href) => {
    state.search = search
    render(<AgentsPage />)
    expect(state.replace).toHaveBeenCalledWith(href)
    expect(screen.queryByTestId('studio')).toBeNull()
    expect(screen.queryByTestId('classic')).toBeNull()
  })

  it('a link with no old parameter keeps the Roster and sends nobody anywhere', () => {
    state.search = 'q=finance'
    render(<AgentsPage />)
    expect(screen.getByTestId('studio')).toBeInTheDocument()
    expect(state.replace).not.toHaveBeenCalled()
  })
})

describe('Old ?tab= links (PRD-291 US-204, §4.10)', () => {
  it.each([
    ['tab=org-chart', '/agents/org-chart'],
    ['tab=skills', '/agents/skills'],
    ['tab=roster', '/agents'],
    ['tab=configuration', '/agents'],
    ['tab=unknown', '/agents'],
  ])('?%s is replaced by %s, with nothing drawn first', (search, href) => {
    state.search = search
    render(<AgentsPage />)
    expect(state.replace).toHaveBeenCalledWith(href)
    expect(screen.queryByTestId('studio')).toBeNull()
    expect(screen.queryByTestId('classic')).toBeNull()
  })

  it('the same in the Classic style', () => {
    state.studio = false
    state.search = 'tab=skills'
    render(<AgentsPage />)
    expect(state.replace).toHaveBeenCalledWith('/agents/skills')
    expect(screen.queryByTestId('classic')).toBeNull()
  })

  it('an agent link wins over a page tab beside it', () => {
    state.search = 'agent=12&tab=skills'
    render(<AgentsPage />)
    expect(state.replace).toHaveBeenCalledWith('/agents/12')
    expect(state.replace).toHaveBeenCalledTimes(1)
  })
})
