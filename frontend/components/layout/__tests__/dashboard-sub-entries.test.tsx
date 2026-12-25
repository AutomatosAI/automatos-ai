/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — the saved dashboards as sub-entries under Dashboards,
 * in both builds of the side menu: Studio's sidebar (expanded, and folded to its rail) and the classic rail (expanded,
 * and folded to icons). Each links to the dashboard's own page, "New dashboard" comes last, the page that is a
 * dashboard is marked, and the group opens by itself there.
 *
 * The loader reads the list this person may open (`GET /api/dashboards`, mocked) into the menus: only what the list
 * holds is drawn, a manager gets "New dashboard" and anyone else does not, and the sub-entries follow the list's cache,
 * which a save, a rename and a delete change (hooks/use-dashboard-edit.ts). `apiClient` and the workspace are mocked as
 * the neighbouring tests do.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

vi.setConfig({ testTimeout: 30_000 })

const nav = vi.hoisted(() => ({ pathname: '/chat' }))
const api = vi.hoisted(() => ({ listDashboards: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))
// One stable object: a fresh one per render would be a new dependency on every render.
const icons = vi.hoisted(() => ({ data: {} as Record<string, string> }))

vi.mock('next/navigation', () => ({ usePathname: () => nav.pathname }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => icons }))
vi.mock('@/components/shared', () => ({
  PremiumIcon: ({ name }: { name: string }) => <span data-testid="premium-icon" data-name={name} />,
}))

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { dashboardKeys } from '@/hooks/use-dashboards'
import { RECORD } from '@/lib/dashboards/__tests__/fixtures'
import { NEW_DASHBOARD } from '@/lib/dashboards/labels-at-rest'
import type { DashboardListItem } from '@/lib/dashboards/types'
import { resetMenu, showMenu } from '@/lib/menu/store'
import { CORE_MENU, menuWithDashboards } from '@/lib/menu/__tests__/menu-fixture'

import { dashboardChildren } from '../nav-sub-entries/dashboard-entries'
import { DashboardEntriesLoader } from '../nav-sub-entries/dashboard-entries-loader'
import { useDashboardEntriesStore } from '../nav-sub-entries/dashboard-entries-store'
import { pressWithPointer, stubLayoutObserver } from '../nav-sub-entries/__tests__/rail-menu-driver'
import { Sidebar } from '../sidebar'
import { StudioSidebar } from '../studio-sidebar'

function item(id: string, title: string): DashboardListItem {
  return { ...RECORD, id, title, shown: true, waiting: false, can_approve: false }
}

const ORDERS = item('d-orders', 'Orders this week')
const SPEND = item('d-spend', 'Spend')
const HREFS = ['/dashboards/d-orders', '/dashboards/d-spend', '/dashboards/new']
const SHOW = 'Show Dashboards pages'
const HIDE = 'Hide Dashboards pages'

function listOf(chevron: HTMLElement): HTMLElement {
  return document.getElementById(chevron.getAttribute('aria-controls') ?? '') as HTMLElement
}

function hrefs(list: HTMLElement): string[] {
  return Array.from(list.querySelectorAll('a')).map((a) => a.getAttribute('href') ?? '')
}

/** The served menu with Dashboards, and the two dashboards as its sub-entries, as the loader leaves them. */
function showDashboards(pathname: string) {
  nav.pathname = pathname
  showMenu(menuWithDashboards(CORE_MENU))
  useDashboardEntriesStore.getState().show(dashboardChildren([ORDERS, SPEND], true))
}

beforeAll(stubLayoutObserver)

afterEach(() => {
  cleanup()
  resetMenu()
  useDashboardEntriesStore.getState().show([])
  api.listDashboards.mockReset()
  workspaceState.workspace.role = 'owner'
  nav.pathname = '/chat'
})

describe('Studio’s sidebar', () => {
  it('draws each dashboard under Dashboards as a link to its page, then New dashboard, closed away from them', () => {
    showDashboards('/chat')
    renderWithQuery(<StudioSidebar />)
    const chevron = screen.getByRole('button', { name: SHOW })
    expect(chevron).toHaveAttribute('aria-expanded', 'false')
    expect(hrefs(listOf(chevron))).toEqual(HREFS)
    // The list is closed (hidden), so its links are found with hidden: true.
    expect(within(listOf(chevron)).getByRole('link', { name: NEW_DASHBOARD, hidden: true })).toHaveAttribute('href', '/dashboards/new')
  })

  it('opens by itself on a dashboard’s page and marks that dashboard', () => {
    showDashboards('/dashboards/d-spend')
    const { container } = renderWithQuery(<StudioSidebar />)
    const chevron = screen.getByRole('button', { name: HIDE })
    expect(listOf(chevron)).not.toHaveAttribute('hidden')
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/dashboards/d-spend')
    expect(current[0]).toHaveClass('sh-sub')
  })

  it('folded to its rail, lists them in the small menu of the Dashboards icon', async () => {
    showDashboards('/chat')
    renderWithQuery(<StudioSidebar collapsed />)
    pressWithPointer(screen.getByRole('button', { name: 'Dashboards' }))
    const menu = await screen.findByRole('menu')
    expect(within(menu).getAllByRole('menuitem').map((one) => one.getAttribute('href'))).toEqual(HREFS)
  })
})

describe('the classic rail', () => {
  it('draws each dashboard under Dashboards as a link to its page, then New dashboard', () => {
    showDashboards('/dashboards/d-orders')
    const { container } = render(<Sidebar collapsed={false} onToggle={() => {}} />)
    const chevron = screen.getByRole('button', { name: HIDE })
    expect(hrefs(listOf(chevron))).toEqual(HREFS)
    const current = container.querySelectorAll('[aria-current="page"]')
    expect(current).toHaveLength(1)
    expect(current[0]).toHaveAttribute('href', '/dashboards/d-orders')
  })

  it('folded to icons, lists them in the small menu of the Dashboards icon', async () => {
    showDashboards('/chat')
    render(<Sidebar collapsed onToggle={() => {}} />)
    pressWithPointer(screen.getByRole('button', { name: 'Dashboards' }))
    const menu = await screen.findByRole('menu')
    expect(within(menu).getAllByRole('menuitem').map((one) => one.getAttribute('href'))).toEqual(HREFS)
    expect(within(menu).getByRole('menuitem', { name: NEW_DASHBOARD })).toBeInTheDocument()
  })
})

describe('the loader', () => {
  function renderWithLoader() {
    nav.pathname = '/chat'
    showMenu(menuWithDashboards(CORE_MENU))
    return renderWithQuery(
      <>
        <DashboardEntriesLoader />
        <StudioSidebar />
      </>,
    )
  }

  it('draws only the dashboards the list holds, and New dashboard for a manager', async () => {
    api.listDashboards.mockResolvedValue([ORDERS, SPEND])
    renderWithLoader()
    const chevron = await screen.findByRole('button', { name: SHOW })
    expect(hrefs(listOf(chevron))).toEqual(HREFS)
  })

  it('gives anyone who is not a manager the dashboards and no New dashboard', async () => {
    workspaceState.workspace.role = 'viewer'
    api.listDashboards.mockResolvedValue([ORDERS])
    renderWithLoader()
    const chevron = await screen.findByRole('button', { name: SHOW })
    expect(hrefs(listOf(chevron))).toEqual(['/dashboards/d-orders'])
  })

  it('draws no sub-entry while nothing is saved: the entry goes to the Dashboards page', async () => {
    api.listDashboards.mockResolvedValue([])
    const { container } = renderWithLoader()
    await waitFor(() => expect(api.listDashboards).toHaveBeenCalled())
    expect(screen.queryByRole('button', { name: SHOW })).toBeNull()
    expect(container.querySelector('nav a[href="/dashboards"]')).not.toBeNull()
  })

  it('follows the list after a save, a rename and a delete', async () => {
    api.listDashboards.mockResolvedValue([ORDERS])
    const { client } = renderWithLoader()
    await screen.findByRole('button', { name: SHOW })
    // A save of a new dashboard, then a rename, then a delete, as the list's cache holds them after each.
    act(() => client.setQueryData(dashboardKeys.list('ws-1'), [ORDERS, SPEND]))
    await waitFor(() => expect(hrefs(listOf(screen.getByRole('button', { name: SHOW })))).toEqual(HREFS))
    act(() => client.setQueryData(dashboardKeys.list('ws-1'), [{ ...ORDERS, title: 'Orders by week' }, SPEND]))
    fireEvent.click(screen.getByRole('button', { name: SHOW }))
    expect(await screen.findByRole('link', { name: 'Orders by week' })).toHaveAttribute('href', '/dashboards/d-orders')
    act(() => client.setQueryData(dashboardKeys.list('ws-1'), [SPEND]))
    await waitFor(() => expect(screen.queryByRole('link', { name: 'Orders by week' })).toBeNull())
    expect(screen.getByRole('link', { name: 'Spend' })).toHaveAttribute('href', '/dashboards/d-spend')
  })
})
