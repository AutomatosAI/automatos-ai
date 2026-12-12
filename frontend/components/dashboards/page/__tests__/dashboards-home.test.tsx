/**
 * PRD-300 US-211 and the page at rest (owner's decision of 12 Dec 2026) — the Dashboards page's content. The saved
 * dashboards are the side menu's sub-entries (their tests: components/layout/nav-sub-entries/__tests__/
 * dashboard-entries.test.ts and components/layout/__tests__/dashboard-sub-entries.test.tsx), so the page holds no list
 * of its own: with dashboards, it opens the first one, for a manager and for anyone else. With none, a manager gets the
 * title, the line naming the workspace, a quiet link to the components page and the first visit's starting point (its
 * screens are tested in ../../draft), with no box and no Tell Auto bar; anyone else gets the empty state's two lines.
 * `apiClient` and the workspace are mocked as the neighbouring tests do.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

const api = vi.hoisted(() => ({ listDashboards: vi.fn(), getDashboardStarters: vi.fn(), getDashboardSources: vi.fn(), draftDashboard: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'admin' as string, dashboards: true },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
const router = vi.hoisted(() => ({ push: vi.fn(), replace: vi.fn() }))

// The page opens the first dashboard with the router; a first visit's Save it opens the new one.
vi.mock('next/navigation', () => ({ useRouter: () => router, usePathname: () => '/dashboards' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, lede, actions }: { title: string; lede?: string; actions?: ReactNode }) => (
    <header>
      <h1>{title}</h1>
      <p data-testid="lede">{lede}</p>
      {actions}
    </header>
  ),
}))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('@/components/dashboards/draft/__tests__/draft-fixtures')
  return { DashboardSurface: StandInSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { BY_WIDTH_DOCUMENT, RECORD } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import {
  COMPONENTS_LINK,
  DASHBOARDS,
  NOTHING_SHARED,
  NOTHING_SHARED_LINE,
  START_FROM_CONNECTED,
  WHAT_TO_SEE,
  managerLede,
  memberLede,
} from '@/lib/dashboards/labels'
import { EDIT_IT, STARTING_POINT } from '@/lib/dashboards/labels-at-rest'
import { TELL_AUTO } from '@/lib/dashboards/labels-tell-auto'
import type { DashboardListItem, Starter } from '@/lib/dashboards/types'

import { draftAnswerOf } from '../../draft/__tests__/draft-fixtures'
import { DashboardsHome } from '../dashboards-home'

function item(overrides: Partial<DashboardListItem>): DashboardListItem {
  return { ...RECORD, shown: true, waiting: false, can_approve: false, ...overrides }
}

const SHOWN = item({ id: 'd-shown', title: 'Orders this week', described_as: 'Orders and refunds this week.' })
const PRIVATE = item({ id: 'd-private', title: 'Spend', audience: 'managers' })
const AGENTS: Starter = {
  key: 'agents_week',
  title: 'Your agents, the last 7 days',
  described_as: 'Tasks finished, Deliverables, what waits for you, and spend.',
  apps: [],
  ready: true,
  document: BY_WIDTH_DOCUMENT,
}

function renderHome(list: readonly DashboardListItem[], starters: readonly Starter[] = []) {
  api.listDashboards.mockResolvedValue(list)
  api.getDashboardStarters.mockResolvedValue(starters)
  api.getDashboardSources.mockResolvedValue({ apps: [{ app: 'SHOP', label: 'Shop', read_actions: 2 }] })
  return renderWithQuery(<DashboardsHome />)
}

afterEach(() => {
  cleanup()
  api.listDashboards.mockReset()
  api.getDashboardStarters.mockReset()
  api.getDashboardSources.mockReset()
  api.draftDashboard.mockReset()
  router.push.mockReset()
  router.replace.mockReset()
  useDraftStore.getState().clear()
  workspaceState.workspace.role = 'admin'
  workspaceState.workspace.id = 'ws-1'
})

describe('a manager’s Dashboards page', () => {
  it('opens the first dashboard, the one the menu’s Dashboards entry goes to, and draws no list of its own', async () => {
    renderHome([SHOWN, PRIVATE])
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith('/dashboards/d-shown'))
    expect(screen.queryByRole('heading', { name: SHOWN.title })).toBeNull()
    expect(screen.queryByRole('link', { name: new RegExp(PRIVATE.title) })).toBeNull()
    expect(api.getDashboardStarters).not.toHaveBeenCalled()
  })

  it('with no dashboard yet: the title, the line naming the workspace, the components link and the starting points, with no box and no bar', async () => {
    renderHome([])
    expect(await screen.findByRole('heading', { name: START_FROM_CONNECTED })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: DASHBOARDS })).toBeInTheDocument()
    expect(screen.getByTestId('lede')).toHaveTextContent(managerLede('Acme'))
    expect(screen.getByRole('link', { name: COMPONENTS_LINK })).toHaveAttribute('href', '/dashboards/components')
    expect(screen.queryByLabelText(WHAT_TO_SEE)).toBeNull()
    expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
    expect(screen.queryByText(NOTHING_SHARED)).toBeNull()
    expect(router.replace).not.toHaveBeenCalled()
  })

  it('starts afresh when the workspace changes: a starting point edited in one workspace is not held for the next', async () => {
    api.draftDashboard.mockResolvedValue(draftAnswerOf())
    const view = renderHome([], [AGENTS])
    fireEvent.click(within(await screen.findByRole('region', { name: STARTING_POINT })).getByRole('button', { name: EDIT_IT }))
    expect(await screen.findByLabelText(TELL_AUTO)).toBeInTheDocument()
    workspaceState.workspace.id = 'ws-2'
    view.rerender(
      <QueryClientProvider client={view.client}>
        <DashboardsHome />
      </QueryClientProvider>,
    )
    expect(await screen.findByRole('region', { name: STARTING_POINT })).toBeInTheDocument()
    expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
  })

  it('says the list failed to load and offers Retry', async () => {
    api.listDashboards.mockRejectedValue(Object.assign(new Error('Not allowed.'), { status: 403 }))
    api.getDashboardSources.mockResolvedValue({ apps: [] })
    renderWithQuery(<DashboardsHome />)
    expect(await screen.findByRole('alert')).toHaveTextContent('Not allowed.')
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument()
  })
})

describe('anyone else’s Dashboards page', () => {
  it('opens the first dashboard shared with them', async () => {
    workspaceState.workspace.role = 'viewer'
    renderHome([item({ ...SHOWN, waiting: null })])
    await waitFor(() => expect(router.replace).toHaveBeenCalledWith('/dashboards/d-shown'))
    expect(api.getDashboardStarters).not.toHaveBeenCalled()
  })

  it('says nothing has been shared yet, in two lines, with no control', async () => {
    workspaceState.workspace.role = 'member'
    renderHome([])
    const empty = await screen.findByTestId('nothing-shared')
    expect(within(empty).getByText(NOTHING_SHARED)).toBeInTheDocument()
    expect(within(empty).getByText(NOTHING_SHARED_LINE)).toBeInTheDocument()
    expect(screen.getByTestId('lede')).toHaveTextContent(memberLede('Acme'))
    expect(screen.queryAllByRole('button')).toHaveLength(0)
    expect(screen.queryAllByRole('link')).toHaveLength(0)
  })
})
