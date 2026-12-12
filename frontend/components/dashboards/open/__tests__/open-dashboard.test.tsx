/**
 * PRD-300 US-212 — a dashboard, open. A manager gets the bar with its words and controls: who can see it (saved at
 * once, the cache following, the outcome said), Refresh (asked once, then not pressable for the seconds the server
 * allows, the tiles saying "Refreshing"), and Delete after its confirmation, back to the list with its cache
 * corrected, and the box for changing it by saying. Anyone else gets the words and no control, and no box. A tile's menu holds "How this is made" (and, for a manager,
 * "Change", which opens the panel for changing it by saying: tested beside the draft screens, and "Remove": tested
 * beside the editor), which opens the sheet for that tile. An id the server answers 404 for is the app's not-found. `apiClient` and the workspace are
 * mocked as the neighbouring tests do; Tiles' surface is a stand-in that draws one tile's real menu.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  getDashboard: vi.fn(),
  getDashboardData: vi.fn(),
  changeDashboard: vi.fn(),
  deleteDashboard: vi.fn(),
  refreshDashboard: vi.fn(),
  getDashboardSources: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))
const toast = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))
const router = vi.hoisted(() => ({ push: vi.fn() }))
const notFound = vi.hoisted(() => vi.fn())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('sonner', () => ({ toast }))
vi.mock('next/navigation', () => ({ notFound, useRouter: () => router }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/components/shared/page-header', () => ({ PageHeader: ({ title }: { title: string }) => <h1>{title}</h1> }))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('./open-fixtures')
  return { DashboardSurface: StandInSurface }
})
vi.mock('@/components/dashboards/tiles/how-made-sheet', () => ({
  HowMadeSheet: ({ open, label, feed, dashboard }: { open: boolean; label: string; feed?: { status: string }; dashboard: { title: string } }) =>
    open ? (
      <div role="dialog" aria-label="the sheet">
        {label} · {feed?.status} · {dashboard.title}
      </div>
    ) : null,
}))

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { dashboardKeys } from '@/hooks/use-dashboards'
import { DASHBOARD_ID, RECORD } from '@/lib/dashboards/__tests__/fixtures'
import {
  DELETE,
  DELETED_WITH_IT,
  DELETE_THIS_DASHBOARD,
  DESCRIBED_AS,
  HOW_THIS_IS_MADE,
  MADE_BY_AUTO,
  MANAGERS_ONLY,
  MORE_FOR_DASHBOARD,
  NOTHING_SHOWN_YET,
  REFRESH,
  REFRESHED_JUST_NOW,
  REMOVE,
  SAVED_MANAGERS_ONLY,
  SAVE_WHO_CAN_SEE,
  WHO_CAN_SEE,
  dashboardDeleted,
  deleteTitle,
  everyoneIn,
  refreshAgainIn,
  tileMenu,
} from '@/lib/dashboards/labels'
import { ASK_AUTO_ABOUT_TILE, TELL_AUTO } from '@/lib/dashboards/labels-tell-auto'
import type { DashboardListItem } from '@/lib/dashboards/types'

import { OpenDashboard } from '../open-dashboard'
import { REFRESH_ANSWER, TILE_LABEL, changeOf, dataOf, readOf } from './open-fixtures'

const OLD_FIGURES = '2026-12-10T21:02:00Z'
const bar = () => screen.getByTestId('dashboard-bar')

function renderOpen() {
  return renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
}

async function openMenu(name: string): Promise<HTMLElement> {
  fireEvent.keyDown(await screen.findByRole('button', { name }), { key: 'Enter' })
  return screen.findByRole('menu')
}

function itemNames(menu: HTMLElement): readonly string[] {
  return within(menu).getAllByRole('menuitem').map((item) => item.textContent ?? '')
}

beforeEach(() => {
  // jsdom has no layout: the app's dropdown measures its trigger.
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  api.getDashboard.mockResolvedValue(readOf())
  api.getDashboardSources.mockResolvedValue({ apps: [] })
  api.getDashboardData.mockResolvedValue(dataOf(OLD_FIGURES))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const mock of Object.values(api)) mock.mockReset()
  toast.success.mockReset()
  toast.error.mockReset()
  router.push.mockReset()
  notFound.mockReset()
  workspaceState.workspace.role = 'owner'
})

describe('a dashboard, open, for a manager', () => {
  it('shows the title, the bar with its words and controls, and the tiles', async () => {
    renderOpen()
    expect(await screen.findByTestId('surface')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: RECORD.title })).toBeInTheDocument()
    expect(within(bar()).getByText(MADE_BY_AUTO)).toBeInTheDocument()
    expect(within(bar()).getByRole('button', { name: everyoneIn('Acme') })).toHaveAttribute('aria-haspopup', 'dialog')
    expect(within(bar()).getByTestId('bar-refreshed')).toHaveTextContent(/^Refreshed /)
    expect(within(bar()).getByRole('button', { name: REFRESH })).toBeEnabled()
    expect(within(bar()).getByRole('button', { name: MORE_FOR_DASHBOARD })).toBeInTheDocument()
    expect(within(bar()).getByText(DESCRIBED_AS)).toBeInTheDocument()
    expect(within(bar()).getByText(RECORD.described_as ?? '')).toBeInTheDocument()
    expect(screen.getByTestId('surface-refreshing')).toHaveTextContent('at rest')
    expect(screen.getByLabelText(TELL_AUTO)).toBeInTheDocument()
  })

  it('gives a tile’s menu How this is made, Ask Auto about this tile and Remove, and How this is made opens the sheet for that tile', async () => {
    renderOpen()
    const menu = await openMenu(tileMenu(TILE_LABEL))
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE, ASK_AUTO_ABOUT_TILE, REMOVE])
    fireEvent.click(within(menu).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))
    const sheet = await screen.findByRole('dialog', { name: 'the sheet' })
    expect(sheet).toHaveTextContent(`${TILE_LABEL} · ok · ${RECORD.title}`)
  })

  it('saves who can see it at once, says so, and the bar follows the answer in the cache', async () => {
    api.getDashboard.mockReset()
    api.getDashboard.mockResolvedValueOnce(readOf()).mockReturnValue(new Promise(() => undefined))
    api.changeDashboard.mockResolvedValue(changeOf({ audience: 'managers' }))
    renderOpen()
    fireEvent.click(await screen.findByRole('button', { name: everyoneIn('Acme') }))
    const dialog = await screen.findByRole('dialog', { name: WHO_CAN_SEE })
    const save = within(dialog).getByRole('button', { name: SAVE_WHO_CAN_SEE })
    expect(save).toBeDisabled()
    fireEvent.click(within(dialog).getByRole('radio', { name: /^Managers only/ }))
    expect(save).toBeEnabled()
    fireEvent.click(save)
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(SAVED_MANAGERS_ONLY))
    expect(api.changeDashboard).toHaveBeenCalledWith(DASHBOARD_ID, { audience: 'managers' })
    await waitFor(() => expect(screen.queryByRole('dialog', { name: WHO_CAN_SEE })).toBeNull())
    expect(await within(bar()).findByRole('button', { name: MANAGERS_ONLY })).toBeInTheDocument()
  })

  it('opens Who can see it from the More menu too', async () => {
    renderOpen()
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    expect(itemNames(menu)).toEqual([WHO_CAN_SEE, DELETE_THIS_DASHBOARD])
    fireEvent.click(within(menu).getByRole('menuitem', { name: WHO_CAN_SEE }))
    expect(await screen.findByRole('dialog', { name: WHO_CAN_SEE })).toBeInTheDocument()
  })

  it('asks for a refresh once, then cannot ask again for the minute, and the tiles say Refreshing', async () => {
    api.refreshDashboard.mockResolvedValue(REFRESH_ANSWER)
    renderOpen()
    fireEvent.click(await within(await screen.findByTestId('dashboard-bar')).findByRole('button', { name: REFRESH }))
    const done = await within(bar()).findByRole('button', { name: REFRESHED_JUST_NOW })
    expect(done).toBeDisabled()
    expect(screen.getByTestId('refresh-again')).toHaveTextContent(refreshAgainIn(60))
    expect(done).toHaveAttribute('aria-describedby', screen.getByTestId('refresh-again').id)
    expect(screen.getByTestId('surface-refreshing')).toHaveTextContent('refreshing')
    fireEvent.click(done)
    expect(api.refreshDashboard).toHaveBeenCalledTimes(1)
    expect(api.refreshDashboard).toHaveBeenCalledWith(DASHBOARD_ID)
  })

  it('cannot ask again for the seconds a refusal gives, and says when, with no error', async () => {
    api.refreshDashboard.mockRejectedValue(
      Object.assign(new Error('Too soon.'), { status: 429, headers: new Headers({ 'Retry-After': '42' }) }),
    )
    renderOpen()
    fireEvent.click(await within(await screen.findByTestId('dashboard-bar')).findByRole('button', { name: REFRESH }))
    expect(await screen.findByText(refreshAgainIn(42))).toBeInTheDocument()
    expect(within(bar()).getByRole('button', { name: REFRESH })).toBeDisabled()
    expect(toast.error).not.toHaveBeenCalled()
    expect(screen.getByTestId('surface-refreshing')).toHaveTextContent('at rest')
  })

  it('deletes it after the confirmation, says so, corrects the list and goes back to the Dashboards page', async () => {
    api.deleteDashboard.mockResolvedValue({ deleted: DASHBOARD_ID, versions: 2 })
    const listed: DashboardListItem = { ...RECORD, shown: true, waiting: false, can_approve: false }
    const { client } = renderOpen()
    client.setQueryData(dashboardKeys.list('ws-1'), [listed])
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    fireEvent.click(within(menu).getByRole('menuitem', { name: DELETE_THIS_DASHBOARD }))
    const confirm = await screen.findByRole('alertdialog', { name: deleteTitle(RECORD.title) })
    expect(within(confirm).getByText(DELETED_WITH_IT)).toBeInTheDocument()
    expect(api.deleteDashboard).not.toHaveBeenCalled()
    fireEvent.click(within(confirm).getByRole('button', { name: DELETE }))
    await waitFor(() => expect(router.push).toHaveBeenCalledWith('/dashboards'))
    expect(api.deleteDashboard).toHaveBeenCalledWith(DASHBOARD_ID)
    expect(toast.success).toHaveBeenCalledWith(dashboardDeleted(RECORD.title))
    expect(client.getQueryData(dashboardKeys.list('ws-1'))).toEqual([])
  })

  it('says nothing is shown yet for a dashboard whose first version waits, with no Refresh', async () => {
    api.getDashboard.mockResolvedValue(
      readOf({
        messages: [],
        document: null,
        refreshed_at: null,
        waiting: { version: 'v-1', by_you: false, created_at: OLD_FIGURES, note: null, saved_by_name: 'Ben' },
      }),
    )
    renderOpen()
    expect(await screen.findByText(NOTHING_SHOWN_YET)).toBeInTheDocument()
    expect(screen.queryByTestId('surface')).toBeNull()
    expect(within(bar()).queryByRole('button', { name: REFRESH })).toBeNull()
    expect(within(bar()).queryByTestId('bar-refreshed')).toBeNull()
    expect(within(bar()).getByRole('button', { name: MORE_FOR_DASHBOARD })).toBeInTheDocument()
  })
})

describe('a dashboard, open, for anyone else', () => {
  it('shows the words and no control, and a tile’s menu holds How this is made alone', async () => {
    workspaceState.workspace.role = 'viewer'
    renderOpen()
    expect(await screen.findByTestId('surface')).toBeInTheDocument()
    expect(within(bar()).getByTestId('bar-audience')).toHaveTextContent(everyoneIn('Acme'))
    expect(within(bar()).getByTestId('bar-refreshed')).toHaveTextContent(/^Refreshed /)
    expect(within(bar()).getByText(RECORD.described_as ?? '')).toBeInTheDocument()
    expect(within(bar()).queryAllByRole('button')).toHaveLength(0)
    expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
    const menu = await openMenu(tileMenu(TILE_LABEL))
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE])
  })
})

describe('an id the server does not answer', () => {
  it('is the app’s normal not-found, with nothing of the dashboard drawn', async () => {
    api.getDashboard.mockRejectedValue(Object.assign(new Error('Dashboard not found.'), { status: 404 }))
    renderOpen()
    await waitFor(() => expect(notFound).toHaveBeenCalled())
    expect(screen.queryByTestId('dashboard-bar')).toBeNull()
    expect(screen.queryByTestId('surface')).toBeNull()
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
