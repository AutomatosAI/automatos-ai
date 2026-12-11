/**
 * PRD-300 US-215 — changing a dashboard by hand. "Change this dashboard" opens the editor beside the dashboard; each
 * edit (move, remove, add a heading, a paragraph or a row, a tile's label, a chart's kind, a figure's good direction,
 * a table's rows, how often a source refreshes, a heading's words) changes a copy, and the page draws the copy with
 * the shown figures and the changed parts marked, unsaved, without asking the draft route. A refused edit says why
 * and changes nothing. No control changes a tile's source: "Say it to Auto" opens the panel for the tile. Saving
 * with a note says the outcome (shown at once, or waiting); Cancel drops the change after asking. A tile's menu
 * "Remove", outside the editor, is an unsaved change like one made by saying. `apiClient` and the workspace are
 * mocked as the neighbouring tests do; Tiles' surface is a stand-in that says what it was handed.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

const api = vi.hoisted(() => ({
  getDashboard: vi.fn(),
  getDashboardData: vi.fn(),
  saveDashboardVersion: vi.fn(),
  draftDashboard: vi.fn(),
  changeDashboard: vi.fn(),
  deleteDashboard: vi.fn(),
  refreshDashboard: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({ notFound: vi.fn(), useRouter: () => ({ push: vi.fn() }), usePathname: () => '/dashboards/one' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => false, useIsMobile: () => false }))
vi.mock('@/components/shared/page-header', () => ({ PageHeader: ({ title }: { title: string }) => <h1>{title}</h1> }))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('./edit-fixtures')
  return { DashboardSurface: StandInSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { draftAnswerOf, refusal, savedChange } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import { dataOf, readOf } from '@/components/dashboards/open/__tests__/open-fixtures'
import { DASHBOARD_ID, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { setLabel } from '@/lib/dashboards/edit'
import {
  ADD_BUTTON,
  ADD_TO_DASHBOARD,
  CANCEL,
  CHANGE_A_TILE,
  CHANGE_THIS_DASHBOARD,
  CHART_KIND_FIELD,
  DRAFT,
  DROP_CHANGE,
  DROP_CHANGE_TITLE,
  EDITOR_TITLE,
  EVERY_FIELD,
  GOOD_FIELD,
  LABEL_FIELD,
  MOVE_DOWN,
  MOVE_UP,
  NEEDS_APPROVAL_NOTICE,
  NOTE_LABEL,
  REMOVE,
  ROW_NEEDS_TWO,
  SAVE_VERSION,
  SAY_IT_TO_AUTO,
  SHOWN_NOW_OUTCOME,
  TABLE_LIMIT_FIELD,
  WAITING_BY_YOU,
  WORDS_FIELD,
  sharedBy,
  tileMenu,
} from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'

import { OpenDashboard } from '../../open/open-dashboard'
import { TABLE_LABEL } from './edit-fixtures'

/** The figure the latest `/data` carries: the editor draws its changes with it. */
const SHOWN_FIGURE = 42
/** A save refused, in the server's words. */
const LABEL_REFUSED = 'A label has 1 to 60 characters.'
const FETCHED_AT = '2026-12-10T21:02:00Z'

function renderOpen() {
  return renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
}

async function openEditor(): Promise<HTMLElement> {
  renderOpen()
  fireEvent.click(await screen.findByRole('button', { name: CHANGE_THIS_DASHBOARD }))
  return screen.findByRole('complementary', { name: EDITOR_TITLE })
}

const row = (id: string) => screen.getByTestId(`editor-row-${id}`)

/** Opens a part's fields from its name. */
function openPart(id: string): HTMLElement {
  fireEvent.click(within(row(id)).getByRole('button', { expanded: false }))
  return row(id)
}

function commit(field: HTMLElement, value: string) {
  fireEvent.change(field, { target: { value } })
  fireEvent.blur(field)
}

function addPart(choice: string) {
  const add = screen.getByTestId('editor-add')
  fireEvent.change(within(add).getByRole('combobox', { name: ADD_TO_DASHBOARD }), { target: { value: choice } })
  fireEvent.click(within(add).getByRole('button', { name: ADD_BUTTON }))
}

const changed = () => screen.getByTestId('surface-changed').textContent ?? ''

/** The page draws the copy unsaved, with the band, the shown figure, and the draft route not asked. */
async function expectUnsaved(marked: readonly string[]) {
  expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
  for (const id of marked) expect(changed().split(' ')).toContain(id)
  expect(screen.getByTestId('surface-figure')).toHaveTextContent(`figure ${SHOWN_FIGURE}`)
  expect(api.draftDashboard).not.toHaveBeenCalled()
  expect(api.saveDashboardVersion).not.toHaveBeenCalled()
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  api.getDashboard.mockResolvedValue(readOf())
  api.getDashboardData.mockResolvedValue(dataOf(FETCHED_AT))
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const mock of Object.values(api)) mock.mockReset()
  useDraftStore.getState().clear()
  workspaceState.workspace.role = 'owner'
})

describe('the editor', () => {
  it('opens beside the dashboard with every part in order, and the open part is outlined on the page', async () => {
    const editor = await openEditor()
    const names = within(editor).getAllByRole('listitem').map((item) => item.getAttribute('data-testid'))
    expect(names).toEqual(['editor-row-title', 'editor-row-intro', 'editor-row-figures', 'editor-row-orders_count', 'editor-row-tasks_chart', 'editor-row-latest'])
    expect(row('figures')).toHaveTextContent('Row 1')
    expect(row('figures')).toHaveTextContent('a row of two')
    expect(within(row('title')).getByRole('button', { name: MOVE_UP })).toBeDisabled()
    openPart('orders_count')
    expect(screen.getByTestId('surface-selected')).toHaveTextContent('orders_count')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('moves a tile within its row, and the page shows the row changed and unsaved', async () => {
    await openEditor()
    fireEvent.click(within(row('orders_count')).getByRole('button', { name: MOVE_DOWN }))
    await expectUnsaved(['figures'])
    expect(screen.getByRole('complementary', { name: EDITOR_TITLE })).toBeInTheDocument()
  })

  it('removes a part, and the page no longer holds it', async () => {
    await openEditor()
    fireEvent.click(within(row('latest')).getByRole('button', { name: REMOVE }))
    await expectUnsaved([])
    expect(screen.getByTestId('surface-parts').textContent?.split(' ')).not.toContain('latest')
  })

  it.each([
    ['heading', ['heading_1']],
    ['text', ['text_1']],
    ['row_3', ['row_1', 'text_1', 'text_2', 'text_3']],
  ])('adds %s at the end, marked changed', async (choice, marked) => {
    await openEditor()
    addPart(choice)
    await expectUnsaved(marked)
    expect(screen.getByTestId('surface-order').textContent?.split(' ').at(-1)).toBe(marked[0])
  })

  it('changes a tile’s label and a figure’s good direction', async () => {
    await openEditor()
    const tile = openPart('orders_count')
    commit(within(tile).getByRole('textbox', { name: LABEL_FIELD }), 'Orders this week')
    await expectUnsaved(['orders_count'])
    expect(within(row('orders_count')).getByRole('button', { expanded: true })).toHaveTextContent('Orders this week')
    fireEvent.click(within(row('orders_count')).getByRole('radio', { name: 'Up' }))
    await waitFor(() => expect(within(row('orders_count')).getByRole('radio', { name: 'Up' })).toHaveAttribute('aria-checked', 'true'))
    expect(screen.getByRole('group', { name: GOOD_FIELD })).toBeInTheDocument()
  })

  it('changes a chart’s kind and a table’s rows shown', async () => {
    await openEditor()
    const chart = openPart('tasks_chart')
    expect(within(chart).getByRole('radio', { name: 'Bars' })).toHaveAttribute('aria-checked', 'true')
    fireEvent.click(within(chart).getByRole('radio', { name: 'Lines' }))
    await expectUnsaved(['tasks_chart'])
    expect(screen.getByRole('group', { name: CHART_KIND_FIELD })).toBeInTheDocument()
    const table = openPart('latest')
    fireEvent.change(within(table).getByRole('combobox', { name: TABLE_LIMIT_FIELD }), { target: { value: '20' } })
    await waitFor(() => expect(changed().split(' ')).toContain('latest'))
  })

  it('changes how often a source refreshes for every tile that shares it, and says how many do', async () => {
    await openEditor()
    const tile = openPart('orders_count')
    expect(within(tile).getByTestId('shared-by')).toHaveTextContent(sharedBy(2, 'Shop · List orders'))
    fireEvent.change(within(tile).getByRole('combobox', { name: EVERY_FIELD }), { target: { value: '900' } })
    await expectUnsaved(['orders_count', 'latest'])
  })

  it('changes a heading’s words', async () => {
    await openEditor()
    commit(within(openPart('title')).getByRole('textbox', { name: WORDS_FIELD }), 'This week')
    await expectUnsaved(['title'])
  })

  it('says why an edit is refused and changes nothing', async () => {
    const editor = await openEditor()
    fireEvent.click(within(row('orders_count')).getByRole('button', { name: REMOVE }))
    expect(within(editor).getByTestId('editor-refused')).toHaveTextContent(ROW_NEEDS_TWO)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(row('orders_count')).toBeInTheDocument()
  })

  it('has no control that changes a tile’s source: what it shows is said, and said to Auto', async () => {
    await openEditor()
    const tile = openPart('orders_count')
    expect(within(tile).getAllByRole('textbox').map((box) => box.getAttribute('aria-label'))).toEqual([LABEL_FIELD])
    expect(within(tile).getAllByRole('combobox').map((box) => box.getAttribute('aria-label'))).toEqual([EVERY_FIELD])
    const shows = within(tile).getByTestId('what-it-shows')
    expect(shows).toHaveTextContent('Shop · List orders')
    expect(shows).toHaveTextContent('The orders, newest first.')
    fireEvent.click(within(shows).getByRole('button', { name: SAY_IT_TO_AUTO }))
    const panel = await screen.findByRole('complementary', { name: CHANGE_A_TILE })
    expect(within(panel).getByRole('heading', { name: 'Orders since Monday' })).toBeInTheDocument()
    expect(screen.queryByRole('complementary', { name: EDITOR_TITLE })).toBeNull()
  })
})

describe('saving and cancelling', () => {
  async function relabel() {
    await openEditor()
    commit(within(openPart('orders_count')).getByRole('textbox', { name: LABEL_FIELD }), 'Orders this week')
    return screen.findByRole('region', { name: DRAFT })
  }

  it('saves the change with its note and says it is shown at once', async () => {
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', false, DASHBOARD_ID))
    const band = await relabel()
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    const save = await screen.findByTestId('save-version')
    fireEvent.change(within(save).getByLabelText(NOTE_LABEL), { target: { value: 'A clearer label' } })
    fireEvent.click(within(save).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(SHOWN_NOW_OUTCOME)
    const document = setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders this week').message
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, document, 'A clearer label')
    expect(screen.queryByRole('complementary', { name: EDITOR_TITLE })).toBeNull()
  })

  it('says, where approval is on, that another manager must approve it, and then that it waits', async () => {
    api.getDashboard.mockResolvedValue(readOf({ needs_approval: true }))
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', true, DASHBOARD_ID))
    const band = await relabel()
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    const save = await screen.findByTestId('save-version')
    expect(save).toHaveTextContent(NEEDS_APPROVAL_NOTICE)
    fireEvent.click(within(save).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(WAITING_BY_YOU)
  })

  it('keeps the change and says the server’s sentence when the save is refused', async () => {
    api.saveDashboardVersion.mockRejectedValue(refusal(422, LABEL_REFUSED))
    const band = await relabel()
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    fireEvent.click(within(await screen.findByTestId('save-version')).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByText(LABEL_REFUSED)).toBeInTheDocument()
    expect(screen.getByRole('region', { name: DRAFT })).toBeInTheDocument()
    expect(screen.getByRole('complementary', { name: EDITOR_TITLE })).toBeInTheDocument()
  })

  it('drops the change after asking, and stores nothing', async () => {
    await relabel()
    const editor = screen.getByRole('complementary', { name: EDITOR_TITLE })
    fireEvent.click(within(editor).getByRole('button', { name: CANCEL }))
    const ask = await screen.findByRole('alertdialog', { name: DROP_CHANGE_TITLE })
    fireEvent.click(within(ask).getByRole('button', { name: DROP_CHANGE }))
    await waitFor(() => expect(screen.queryByRole('complementary', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(api.saveDashboardVersion).not.toHaveBeenCalled()
  })

  it('closes at once when nothing was changed', async () => {
    const editor = await openEditor()
    fireEvent.click(within(editor).getByRole('button', { name: CANCEL }))
    await waitFor(() => expect(screen.queryByRole('complementary', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })
})

describe('a tile’s menu on the open dashboard', () => {
  it('Remove takes the tile out as an unsaved change', async () => {
    renderOpen()
    fireEvent.keyDown(await screen.findByRole('button', { name: tileMenu(TABLE_LABEL) }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    fireEvent.click(within(menu).getByRole('menuitem', { name: REMOVE }))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    await waitFor(() => expect(api.draftDashboard).toHaveBeenCalled())
    const [document, dashboardId] = api.draftDashboard.mock.calls[0]
    expect(dashboardId).toBe(DASHBOARD_ID)
    expect(document.createSurface.components.map((part: { id: string }) => part.id)).not.toContain('latest')
  })
})
