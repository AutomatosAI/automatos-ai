/**
 * PRD-291 US-204 (§4.10) — Org Chart and Skills are pages at their own addresses, `/agents/org-chart` and
 * `/agents/skills`. Each draws its own body and not the others, under Agent Management's head, in both styles:
 * Studio full bleed (as the Roster is), Classic in the classic layout. Skills has its own rows or cards, apart from the
 * Roster's (PRD-315 6.1), so neither page reads the Roster's choice.
 */
import type { ReactNode } from 'react'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const state = vi.hoisted(() => ({ studio: true, subEntriesDrawn: true }))
const seen = vi.hoisted(() => ({ viewModeKeys: [] as string[] }))

vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => state.studio }))
vi.mock('@/hooks/use-page-api', () => ({ usePageAPI: () => {} }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false, useIsTabletOrBelow: () => false }))
vi.mock('@/hooks/use-view-mode', () => ({
  useViewMode: (key: string) => {
    seen.viewModeKeys.push(key)
    return ['list', vi.fn()]
  },
}))
vi.mock('@/lib/api-client', () => ({ apiClient: { setCurrentPage: vi.fn() } }))
vi.mock('@/components/theme-host/use-sub-entries-drawn', () => ({ useSubEntriesDrawn: () => state.subEntriesDrawn }))
vi.mock('next/navigation', () => ({
  useRouter: () => ({ replace: vi.fn(), push: vi.fn() }),
  useSearchParams: () => new URLSearchParams(''),
}))
vi.mock('next/link', () => ({
  default: ({ href, children, ...rest }: { href: string; children?: ReactNode }) => <a href={href} {...rest}>{children}</a>,
}))
vi.mock('@/components/layout/main-layout', () => ({
  MainLayout: ({ children, fullBleed }: { children: ReactNode; fullBleed?: boolean }) => (
    <div data-testid="main-layout" data-full-bleed={fullBleed ? 'true' : 'false'}>{children}</div>
  ),
}))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, titleAccent, eyebrow, actions }: { title: string; titleAccent: string; eyebrow: string; actions?: ReactNode }) => (
    <header><p>{eyebrow}</p><h1>{title} {titleAccent}</h1>{actions}</header>
  ),
}))
// Neither page reads the agents: the Roster's data hook is never called.
const rosterData = vi.hoisted(() => vi.fn())
vi.mock('@/components/agents/roster/use-roster-data', () => ({ useRosterData: rosterData }))
vi.mock('@/components/agents/agent-roster', () => ({ AgentRoster: () => <div data-testid="agent-roster" /> }))
vi.mock('@/components/agents/org-chart-tab', () => ({ OrgChartTab: () => <div data-testid="body-org-chart" /> }))
vi.mock('@/components/agents/skills/workspace-skills-tab', () => ({ WorkspaceSkillsTab: () => <div data-testid="body-skills" /> }))

import OrgChartRoute from '@/app/agents/org-chart/page'
import SkillsRoute from '@/app/agents/skills/page'

afterEach(() => {
  cleanup()
  Object.assign(state, { studio: true, subEntriesDrawn: true })
  Object.assign(seen, { viewModeKeys: [] })
})

const STYLES = [
  ['Studio', true, 'true'],
  ['Classic', false, 'false'],
] as const

describe.each(STYLES)('%s', (_style, studio, fullBleed) => {
  it('/agents/org-chart draws Org Chart only, under its own name', () => {
    state.studio = studio
    render(<OrgChartRoute />)
    expect(screen.getByTestId('main-layout')).toHaveAttribute('data-full-bleed', fullBleed)
    expect(screen.getByRole('heading', { level: 1, name: 'Org Chart' })).toBeInTheDocument()
    expect(screen.getByTestId('body-org-chart')).toBeInTheDocument()
    expect(screen.queryByTestId('body-skills')).toBeNull()
    expect(screen.queryByTestId('agent-roster')).toBeNull()
    expect(screen.queryByRole('button', { name: /Refresh/ })).toBeNull()
    expect(screen.queryByRole('link', { name: /New agent/ })).toBeNull()
    expect(rosterData).not.toHaveBeenCalled()
  })

  it("/agents/skills draws Skills only, and does not read the Roster's Grid or List", () => {
    state.studio = studio
    render(<SkillsRoute />)
    expect(screen.getByTestId('main-layout')).toHaveAttribute('data-full-bleed', fullBleed)
    expect(screen.getByRole('heading', { level: 1, name: 'Skills' })).toBeInTheDocument()
    expect(screen.getByTestId('body-skills')).toBeInTheDocument()
    expect(screen.queryByTestId('body-org-chart')).toBeNull()
    expect(screen.queryByTestId('agent-roster')).toBeNull()
    expect(seen.viewModeKeys).not.toContain('agents')
  })

  it('marks its own page in the row of links where the row is drawn, and draws none where the menu does', () => {
    state.studio = studio
    render(<SkillsRoute />)
    expect(screen.queryByRole('navigation', { name: 'Agent Management sections' })).toBeNull()
    cleanup()
    state.subEntriesDrawn = false
    render(<OrgChartRoute />)
    const row = screen.getByRole('navigation', { name: 'Agent Management sections' })
    const current = Array.from(row.querySelectorAll('a[aria-current="page"]')).map((link) => link.getAttribute('href'))
    expect(current).toEqual(['/agents/org-chart'])
  })
})
