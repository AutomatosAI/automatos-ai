/**
 * PRD-300 US-212 and the page at rest (owner's decision of 12 Dec 2026) — a dashboard, open. At rest the page is its
 * title, Edit (a manager's) and the "⋯" menu beside it, and the tiles: no bar above the dashboard, no Tell Auto bar
 * and no frame. The menu says who made it, who can see it, when it was refreshed and what it was described as; a
 * manager's also holds Refresh (asked once, then not pressable for the seconds the server allows, the tiles saying
 * "Refreshing"), History, Who can see it (saved at once, the cache following, the outcome said), the components page
 * and Delete (after its confirmation, back to the Dashboards page with the list corrected). Edit shows the editor and
 * the Tell Auto bar; Done hides both. A tile's menu holds "How this is made" (which opens the sheet for that tile),
 * and for a manager "Ask Auto about this tile", which starts editing with the tile attached, and Remove (tested beside
 * the editor; here, at rest, when it would replace a draft held for another dashboard: asked first, editing only once
 * the tile is out). Anyone else gets the words and no control. An id the server answers 404 for is the app's not-found.
 * `apiClient` and the workspace are mocked as the neighbouring tests do; Tiles' surface is a stand-in that draws one
 * tile's real menu.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

const api = vi.hoisted(() => ({
  getDashboard: vi.fn(),
  getDashboardData: vi.fn(),
  changeDashboard: vi.fn(),
  deleteDashboard: vi.fn(),
  refreshDashboard: vi.fn(),
  getDashboardSources: vi.fn(),
  draftDashboard: vi.fn(),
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
vi.mock('next/navigation', () => ({ notFound, useRouter: () => router, usePathname: () => '/dashboards/one' }))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => false, useIsMobile: () => false }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => (
    <header>
      <h1>{title}</h1>
      {actions}
    </header>
  ),
}))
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
import { componentOf } from '@/lib/dashboards/document'
import { useDraftStore, type HeldDraft } from '@/lib/dashboards/draft-store'
import {
  COMPONENTS_LINK,
  DELETE,
  DELETED_WITH_IT,
  DELETE_THIS_DASHBOARD,
  DESCRIBED_AS,
  EDITOR_TITLE,
  HISTORY,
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
import { DONE, EDIT } from '@/lib/dashboards/labels-at-rest'
import { KEEP_THE_DRAFT, REPLACE_IT } from '@/lib/dashboards/labels-chat-card'
import { ASK_AUTO_ABOUT_TILE, TELL_AUTO, TELL_AUTO_REGION } from '@/lib/dashboards/labels-tell-auto'
import type { DashboardListItem, PageMessage } from '@/lib/dashboards/types'

import { OpenDashboard } from '../open-dashboard'
import { REFRESH_ANSWER, TILE_ID, TILE_LABEL, changeOf, dataOf, readOf } from './open-fixtures'

const OLD_FIGURES = '2026-12-10T21:02:00Z'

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

/** Nothing of editing is on the page: no editor, no Tell Auto bar, no Done. */
function expectAtRest() {
  expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull()
  expect(screen.queryByRole('region', { name: TELL_AUTO_REGION })).toBeNull()
  expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
  expect(screen.queryByRole('button', { name: DONE })).toBeNull()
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
  useDraftStore.getState().clear()
  workspaceState.workspace.role = 'owner'
})

describe('a dashboard at rest, for a manager', () => {
  it('is the title with Edit and the menu beside it, and the tiles: no bar above them, no Tell Auto bar, no editor', async () => {
    renderOpen()
    expect(await screen.findByTestId('surface')).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: RECORD.title })).toBeInTheDocument()
    const actions = screen.getByTestId('title-actions')
    expect(within(actions).getByRole('button', { name: EDIT })).toBeInTheDocument()
    expect(within(actions).getByRole('button', { name: MORE_FOR_DASHBOARD })).toBeInTheDocument()
    expect(screen.queryByTestId('dashboard-bar')).toBeNull()
    expect(screen.queryByText(DESCRIBED_AS)).toBeNull()
    expect(screen.getByTestId('surface-refreshing')).toHaveTextContent('at rest')
    expectAtRest()
  })

  it('holds in the menu who made it, who can see it, when it was refreshed and its sentence, then the actions', async () => {
    renderOpen()
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    expect(within(menu).getByTestId('fact-made-by')).toHaveTextContent(MADE_BY_AUTO)
    expect(within(menu).getByTestId('fact-audience')).toHaveTextContent(everyoneIn('Acme'))
    expect(within(menu).getByTestId('fact-refreshed')).toHaveTextContent(/Refreshed /)
    expect(within(menu).getByTestId('fact-described-as')).toHaveTextContent(`${DESCRIBED_AS} ${RECORD.described_as ?? ''}`)
    expect(itemNames(menu)).toEqual([REFRESH, HISTORY, WHO_CAN_SEE, COMPONENTS_LINK, DELETE_THIS_DASHBOARD])
    expect(within(menu).getByRole('menuitem', { name: COMPONENTS_LINK })).toHaveAttribute('href', '/dashboards/components')
  })

  it('gives a tile’s menu How this is made, Ask Auto about this tile and Remove, and How this is made opens the sheet for that tile', async () => {
    renderOpen()
    const menu = await openMenu(tileMenu(TILE_LABEL))
    expect(itemNames(menu)).toEqual([HOW_THIS_IS_MADE, ASK_AUTO_ABOUT_TILE, REMOVE])
    fireEvent.click(within(menu).getByRole('menuitem', { name: HOW_THIS_IS_MADE }))
    const sheet = await screen.findByRole('dialog', { name: 'the sheet' })
    expect(sheet).toHaveTextContent(`${TILE_LABEL} · ok · ${RECORD.title}`)
    expectAtRest()
  })

  it('saves who can see it at once from the menu, says so, and the menu follows the answer in the cache', async () => {
    api.getDashboard.mockReset()
    api.getDashboard.mockResolvedValueOnce(readOf()).mockReturnValue(new Promise(() => undefined))
    api.changeDashboard.mockResolvedValue(changeOf({ audience: 'managers' }))
    renderOpen()
    fireEvent.click(within(await openMenu(MORE_FOR_DASHBOARD)).getByRole('menuitem', { name: WHO_CAN_SEE }))
    const dialog = await screen.findByRole('dialog', { name: WHO_CAN_SEE })
    const save = within(dialog).getByRole('button', { name: SAVE_WHO_CAN_SEE })
    expect(save).toBeDisabled()
    fireEvent.click(within(dialog).getByRole('radio', { name: /^Managers only/ }))
    expect(save).toBeEnabled()
    fireEvent.click(save)
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith(SAVED_MANAGERS_ONLY))
    expect(api.changeDashboard).toHaveBeenCalledWith(DASHBOARD_ID, { audience: 'managers' })
    await waitFor(() => expect(screen.queryByRole('dialog', { name: WHO_CAN_SEE })).toBeNull())
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    expect(within(menu).getByTestId('fact-audience')).toHaveTextContent(MANAGERS_ONLY)
  })

  it('asks for a refresh once from the menu, then cannot ask again for the minute, and the tiles say Refreshing', async () => {
    api.refreshDashboard.mockResolvedValue(REFRESH_ANSWER)
    renderOpen()
    fireEvent.click(within(await openMenu(MORE_FOR_DASHBOARD)).getByRole('menuitem', { name: REFRESH }))
    await waitFor(() => expect(screen.getByTestId('surface-refreshing')).toHaveTextContent('refreshing'))
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    const done = within(menu).getByRole('menuitem', { name: REFRESHED_JUST_NOW })
    expect(done).toHaveAttribute('aria-disabled', 'true')
    expect(within(menu).getByTestId('refresh-again')).toHaveTextContent(refreshAgainIn(60))
    expect(done).toHaveAttribute('aria-describedby', within(menu).getByTestId('refresh-again').id)
    fireEvent.click(done)
    expect(api.refreshDashboard).toHaveBeenCalledTimes(1)
    expect(api.refreshDashboard).toHaveBeenCalledWith(DASHBOARD_ID)
  })

  it('cannot ask again for the seconds a refusal gives, and says when, with no error', async () => {
    api.refreshDashboard.mockRejectedValue(
      Object.assign(new Error('Too soon.'), { status: 429, headers: new Headers({ 'Retry-After': '42' }) }),
    )
    renderOpen()
    fireEvent.click(within(await openMenu(MORE_FOR_DASHBOARD)).getByRole('menuitem', { name: REFRESH }))
    await waitFor(() => expect(api.refreshDashboard).toHaveBeenCalled())
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    expect(await within(menu).findByText(refreshAgainIn(42))).toBeInTheDocument()
    expect(within(menu).getByRole('menuitem', { name: REFRESH })).toHaveAttribute('aria-disabled', 'true')
    expect(toast.error).not.toHaveBeenCalled()
    expect(screen.getByTestId('surface-refreshing')).toHaveTextContent('at rest')
  })

  it('deletes it from the menu after the confirmation, says so, corrects the list and goes back to the Dashboards page', async () => {
    api.deleteDashboard.mockResolvedValue({ deleted: DASHBOARD_ID, versions: 2 })
    const listed: DashboardListItem = { ...RECORD, shown: true, waiting: false, can_approve: false }
    const { client } = renderOpen()
    client.setQueryData(dashboardKeys.list('ws-1'), [listed])
    fireEvent.click(within(await openMenu(MORE_FOR_DASHBOARD)).getByRole('menuitem', { name: DELETE_THIS_DASHBOARD }))
    const confirm = await screen.findByRole('alertdialog', { name: deleteTitle(RECORD.title) })
    expect(within(confirm).getByText(DELETED_WITH_IT)).toBeInTheDocument()
    expect(api.deleteDashboard).not.toHaveBeenCalled()
    fireEvent.click(within(confirm).getByRole('button', { name: DELETE }))
    await waitFor(() => expect(router.push).toHaveBeenCalledWith('/dashboards'))
    expect(api.deleteDashboard).toHaveBeenCalledWith(DASHBOARD_ID)
    expect(toast.success).toHaveBeenCalledWith(dashboardDeleted(RECORD.title))
    expect(client.getQueryData(dashboardKeys.list('ws-1'))).toEqual([])
  })

  it('Cancel deletes nothing, and a refused delete is said once with the question kept open', async () => {
    api.deleteDashboard.mockRejectedValue(new Error('down'))
    renderOpen()
    const ask = async () => {
      fireEvent.click(within(await openMenu(MORE_FOR_DASHBOARD)).getByRole('menuitem', { name: DELETE_THIS_DASHBOARD }))
      return within(await screen.findByRole('alertdialog', { name: deleteTitle(RECORD.title) }))
    }
    fireEvent.click((await ask()).getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(api.deleteDashboard).not.toHaveBeenCalled()

    const question = await ask()
    fireEvent.click(question.getByRole('button', { name: DELETE }))
    await waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(question.getByRole('button', { name: DELETE })).toBeEnabled())
    expect(router.push).not.toHaveBeenCalled()
  })

  it('says nothing is shown yet for a dashboard whose first version waits, with no Refresh and no refresh time', async () => {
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
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    expect(within(menu).queryByRole('menuitem', { name: REFRESH })).toBeNull()
    expect(within(menu).queryByTestId('fact-refreshed')).toBeNull()
    expect(within(menu).getByRole('menuitem', { name: DELETE_THIS_DASHBOARD })).toBeInTheDocument()
  })
})

describe('editing, for a manager', () => {
  it('Edit shows the editor and the Tell Auto bar; Done hides both and the page is at rest again', async () => {
    renderOpen()
    fireEvent.click(await screen.findByRole('button', { name: EDIT }))
    expect(await screen.findByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: TELL_AUTO_REGION })).toBeInTheDocument()
    expect(screen.getByLabelText(TELL_AUTO)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: EDIT })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: DONE }))
    await waitFor(() => expectAtRest())
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(screen.getByRole('button', { name: EDIT })).toBeInTheDocument()
    expect(screen.getByTestId('surface')).toBeInTheDocument()
  })

  it('Ask Auto about this tile, from the tile’s menu at rest, starts editing with the tile attached', async () => {
    renderOpen()
    const menu = await openMenu(tileMenu(TILE_LABEL))
    fireEvent.click(within(menu).getByRole('menuitem', { name: ASK_AUTO_ABOUT_TILE }))
    expect(await screen.findByTestId('attached-tiles')).toHaveTextContent(TILE_LABEL)
    expect(screen.getByRole('region', { name: TELL_AUTO_REGION })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: DONE })).toBeInTheDocument()
  })
})

/** The worked dashboard with its row of two figures undone, each figure on the page itself: a row keeps two parts,
 * so the tile could not be removed from it. */
function withoutTheRow(): PageMessage {
  const document = readOf().document as PageMessage
  const parts = document.createSurface.components
  const row = parts.find((part) => part.component === 'Columns')
  const inRow = (row?.children ?? []) as readonly string[]
  const components = parts
    .filter((part) => part !== row)
    .map((part) => (part.id === 'root'
      ? { ...part, children: (part.children as readonly string[]).flatMap((id) => (id === row?.id ? inRow : [id])) }
      : part))
  return { ...document, createSurface: { ...document.createSurface, components } }
}

describe('a tile’s Remove at rest while a draft for another dashboard waits', () => {
  const elsewhere: HeldDraft = {
    workspaceId: 'ws-1',
    draft: { title: 'Another draft', described_as: null, document: readOf().document as PageMessage, dashboard_id: null },
    chatId: 'chat-9',
  }

  beforeEach(() => {
    api.getDashboard.mockResolvedValue(readOf({ document: withoutTheRow() }))
  })

  async function removeTheTile() {
    const menu = await openMenu(tileMenu(TILE_LABEL))
    fireEvent.click(within(menu).getByRole('menuitem', { name: REMOVE }))
    return screen.findByRole('alertdialog')
  }

  it('asks first and opens no editor meanwhile; Keep the draft leaves the page at rest and the draft as it was', async () => {
    useDraftStore.getState().hold(elsewhere)
    renderOpen()
    const ask = await removeTheTile()
    expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull()
    fireEvent.click(within(ask).getByRole('button', { name: KEEP_THE_DRAFT }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expectAtRest()
    expect(useDraftStore.getState().held).toEqual(elsewhere)
  })

  it('Replace it holds the dashboard without the tile, then starts editing', async () => {
    useDraftStore.getState().hold(elsewhere)
    renderOpen()
    fireEvent.click(within(await removeTheTile()).getByRole('button', { name: REPLACE_IT }))
    expect(await screen.findByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    const held = useDraftStore.getState().held
    expect(held?.draft.dashboard_id).toBe(DASHBOARD_ID)
    expect(componentOf(held?.draft.document as PageMessage, TILE_ID)).toBeUndefined()
  })
})

describe('a dashboard, open, for anyone else', () => {
  it('shows the tiles and the menu with the words and no action; no Edit, no Tell Auto bar, and a tile’s menu holds How this is made alone', async () => {
    workspaceState.workspace.role = 'viewer'
    renderOpen()
    expect(await screen.findByTestId('surface')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: EDIT })).toBeNull()
    const menu = await openMenu(MORE_FOR_DASHBOARD)
    expect(within(menu).getByTestId('fact-audience')).toHaveTextContent(everyoneIn('Acme'))
    expect(within(menu).getByTestId('fact-refreshed')).toHaveTextContent(/Refreshed /)
    expect(within(menu).getByTestId('fact-described-as')).toHaveTextContent(RECORD.described_as ?? '')
    expect(within(menu).queryAllByRole('menuitem')).toHaveLength(0)
    fireEvent.keyDown(menu, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
    expectAtRest()
    const tiles = await openMenu(tileMenu(TILE_LABEL))
    expect(itemNames(tiles)).toEqual([HOW_THIS_IS_MADE])
  })
})

describe('an id the server does not answer', () => {
  it('is the app’s normal not-found, with nothing of the dashboard drawn', async () => {
    api.getDashboard.mockRejectedValue(Object.assign(new Error('Dashboard not found.'), { status: 404 }))
    renderOpen()
    await waitFor(() => expect(notFound).toHaveBeenCalled())
    expect(screen.queryByTestId('title-actions')).toBeNull()
    expect(screen.queryByTestId('surface')).toBeNull()
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
