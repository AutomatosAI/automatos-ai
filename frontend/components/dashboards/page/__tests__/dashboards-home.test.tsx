/**
 * PRD-300 US-211 — the Dashboards page's content. A manager sees the workspace's dashboards as cards that open them,
 * with "Waiting for approval" and its two lines on one never shown yet and "A change is waiting for approval" on a
 * shown one with a waiting version, and a quiet link to the components page. Anyone else sees the same cards with
 * no chip and no control; with nothing shared, the empty state's two lines. A manager with no dashboards yet sees the
 * description box and the starting points in place of the list (the draft screens are tested in ../../draft).
 * `apiClient` and the workspace are mocked as the neighbouring tests do.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'

const api = vi.hoisted(() => ({ listDashboards: vi.fn(), getDashboardStarters: vi.fn(), getDashboardSources: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'admin' as string, dashboards: true },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
// A manager's page mounts the description box, whose save opens the new dashboard with the router.
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => '/dashboards' }))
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

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { RECORD } from '@/lib/dashboards/__tests__/fixtures'
import {
  CHANGE_WAITING,
  COMPONENTS_LINK,
  DASHBOARDS,
  MADE_BY_AUTO,
  MANAGERS_ONLY,
  NEVER_APPROVED_LINE,
  NOTHING_SHARED,
  NOTHING_SHARED_LINE,
  START_FROM_CONNECTED,
  WAITING_FOR_APPROVAL,
  WHAT_TO_SEE,
  everyoneIn,
  managerLede,
  memberLede,
  onceApproved,
  workspaceDashboards,
} from '@/lib/dashboards/labels'
import type { DashboardListItem } from '@/lib/dashboards/types'

import { DashboardsHome } from '../dashboards-home'

function item(overrides: Partial<DashboardListItem>): DashboardListItem {
  return { ...RECORD, shown: true, waiting: false, can_approve: false, ...overrides }
}

const SHOWN = item({ id: 'd-shown', title: 'Orders this week', described_as: 'Orders and refunds this week.' })
const CHANGE = item({ id: 'd-change', title: 'Support queue', waiting: true, made_by_auto: false })
const NEW = item({ id: 'd-new', title: 'Stock left', shown: false, waiting: true, described_as: 'How much stock is left.' })
const PRIVATE = item({ id: 'd-private', title: 'Spend', audience: 'managers' })

function renderHome(list: readonly DashboardListItem[]) {
  api.listDashboards.mockResolvedValue(list)
  api.getDashboardStarters.mockResolvedValue([])
  api.getDashboardSources.mockResolvedValue({ apps: [{ app: 'SHOP', label: 'Shop', read_actions: 2 }] })
  return renderWithQuery(<DashboardsHome />)
}

function card(title: string): HTMLElement {
  const heading = screen.getByRole('heading', { name: title })
  const link = heading.closest('a')
  if (link === null) throw new Error(`no card for ${title}`)
  return link
}

afterEach(() => {
  cleanup()
  api.listDashboards.mockReset()
  api.getDashboardStarters.mockReset()
  api.getDashboardSources.mockReset()
  workspaceState.workspace.role = 'admin'
  workspaceState.workspace.id = 'ws-1'
})

describe('a manager’s Dashboards page', () => {
  it('shows the title, the line naming the workspace, the heading with the count, and a card that opens each dashboard', async () => {
    renderHome([SHOWN, PRIVATE])
    expect(await screen.findByRole('heading', { name: SHOWN.title })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: DASHBOARDS })).toBeInTheDocument()
    expect(screen.getByTestId('lede')).toHaveTextContent(managerLede('Acme'))
    expect(screen.getByRole('heading', { name: workspaceDashboards('Acme') })).toBeInTheDocument()
    expect(screen.getByTestId('dashboards-count')).toHaveTextContent('2')
    const shown = card(SHOWN.title)
    expect(shown).toHaveAttribute('href', '/dashboards/d-shown')
    expect(within(shown).getByText(SHOWN.described_as ?? '')).toBeInTheDocument()
    expect(within(shown).getByText(MADE_BY_AUTO)).toBeInTheDocument()
    expect(within(shown).getByText(everyoneIn('Acme'))).toBeInTheDocument()
    expect(within(shown).getByText(/^Changed /)).toBeInTheDocument()
    expect(within(card(PRIVATE.title)).getByText(MANAGERS_ONLY)).toBeInTheDocument()
  })

  it('marks a shown dashboard with a waiting change, and one never shown with its chip and two lines', async () => {
    renderHome([NEW, CHANGE, SHOWN])
    await screen.findByRole('heading', { name: NEW.title })
    const fresh = card(NEW.title)
    expect(within(fresh).getByText(WAITING_FOR_APPROVAL)).toBeInTheDocument()
    expect(within(fresh).getByText(NEVER_APPROVED_LINE)).toBeInTheDocument()
    expect(within(fresh).getByText(onceApproved(everyoneIn('Acme')))).toBeInTheDocument()
    expect(within(fresh).getByText(/^Saved by Ben /)).toBeInTheDocument()
    expect(within(fresh).queryByText(CHANGE_WAITING)).toBeNull()

    const changed = card(CHANGE.title)
    expect(within(changed).getByText(CHANGE_WAITING)).toBeInTheDocument()
    expect(within(changed).queryByText(WAITING_FOR_APPROVAL)).toBeNull()
    expect(within(changed).queryByText(MADE_BY_AUTO)).toBeNull()

    const plain = card(SHOWN.title)
    expect(within(plain).queryByText(CHANGE_WAITING)).toBeNull()
    expect(within(plain).queryByText(WAITING_FOR_APPROVAL)).toBeNull()
  })

  it('has a quiet link to the components page', async () => {
    renderHome([SHOWN])
    await screen.findByRole('heading', { name: SHOWN.title })
    expect(screen.getByRole('link', { name: COMPONENTS_LINK })).toHaveAttribute('href', '/dashboards/components')
  })

  it('shows the description box, and the starting points in place of the list, when there are no dashboards yet', async () => {
    renderHome([])
    expect(await screen.findByRole('heading', { name: START_FROM_CONNECTED })).toBeInTheDocument()
    expect(screen.getByLabelText(WHAT_TO_SEE)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: DASHBOARDS })).toBeInTheDocument()
    expect(screen.getByTestId('lede')).toHaveTextContent(managerLede('Acme'))
    expect(screen.queryByRole('heading', { name: workspaceDashboards('Acme') })).toBeNull()
    expect(screen.queryByText(NOTHING_SHARED)).toBeNull()
    expect(screen.queryByTestId('dashboard-card')).toBeNull()
  })

  it('starts afresh when the workspace changes: nothing typed or kept for one workspace stays for the next', async () => {
    const view = renderHome([])
    const box = await screen.findByLabelText(WHAT_TO_SEE)
    fireEvent.change(box, { target: { value: 'Orders this week' } })
    expect(box).toHaveValue('Orders this week')
    workspaceState.workspace.id = 'ws-2'
    view.rerender(
      <QueryClientProvider client={view.client}>
        <DashboardsHome />
      </QueryClientProvider>,
    )
    expect(await screen.findByLabelText(WHAT_TO_SEE)).toHaveValue('')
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
  it('shows the shared dashboards as cards with no chip, no heading and no control', async () => {
    workspaceState.workspace.role = 'viewer'
    renderHome([item({ ...SHOWN, waiting: null })])
    await screen.findByRole('heading', { name: SHOWN.title })
    expect(screen.getByTestId('lede')).toHaveTextContent(memberLede('Acme'))
    expect(screen.queryByRole('heading', { name: workspaceDashboards('Acme') })).toBeNull()
    expect(screen.queryByText(CHANGE_WAITING)).toBeNull()
    expect(screen.queryByText(WAITING_FOR_APPROVAL)).toBeNull()
    expect(screen.queryByRole('link', { name: COMPONENTS_LINK })).toBeNull()
    expect(screen.queryAllByRole('button')).toHaveLength(0)
    expect(screen.getAllByRole('link')).toHaveLength(1)
  })

  it('says nothing has been shared yet, in two lines, with no control', async () => {
    workspaceState.workspace.role = 'member'
    renderHome([])
    const empty = await screen.findByTestId('nothing-shared')
    expect(within(empty).getByText(NOTHING_SHARED)).toBeInTheDocument()
    expect(within(empty).getByText(NOTHING_SHARED_LINE)).toBeInTheDocument()
    expect(screen.queryAllByRole('button')).toHaveLength(0)
    expect(screen.queryAllByRole('link')).toHaveLength(0)
  })
})
