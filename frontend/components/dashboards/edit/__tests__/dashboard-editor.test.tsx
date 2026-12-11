/**
 * PRD-300 US-215, D24 — changing a dashboard by hand, in place. "Change this dashboard" turns the open dashboard
 * itself editable: the parts of an older dashboard laid out in rows are laid out by width, and that alone draws no
 * band. Each part's frame carries its width chips, a chart's kind chips, Remove, More and Ask Auto; a title changes by
 * clicking it; a part is dragged to its place, before or after another; "More" holds the less common fields and Move up
 * and Move down. Each change makes a copy that the page draws with the shown figures and the changed parts marked,
 * unsaved, without asking the draft route. A refused edit says why and changes nothing. No control changes a tile's
 * source: "Say it to Auto" opens the panel for the tile. Saving with a note says the outcome (shown at once, or
 * waiting); Cancel drops the change after asking. A tile's menu "Remove", outside the editor, is an unsaved change
 * like one made by saying. `apiClient` and the workspace are mocked as the neighbouring tests do; the dashboard is
 * drawn by the real surface.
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
const screenSize = vi.hoisted(() => ({ narrow: false }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({ notFound: vi.fn(), useRouter: () => ({ push: vi.fn() }), usePathname: () => '/dashboards/one' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => screenSize.narrow, useIsMobile: () => screenSize.narrow }))
vi.mock('@/components/shared/page-header', () => ({ PageHeader: ({ title }: { title: string }) => <h1>{title}</h1> }))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { LiveSurface } = await import('@/components/dashboards/tiles/live-surface')
  return { DashboardSurface: LiveSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { draftAnswerOf, refusal, savedChange } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import { dataOf, readOf } from '@/components/dashboards/open/__tests__/open-fixtures'
import { INERT_TILE } from '@/components/dashboards/tiles/tile-context'
import { DASHBOARD_ID, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { setLabel } from '@/lib/dashboards/edit'
import {
  CANCEL,
  CHANGED_NOT_SAVED,
  CHANGE_A_TILE,
  CHANGE_THIS_DASHBOARD,
  DRAFT,
  DROP_CHANGE,
  DROP_CHANGE_TITLE,
  EDITOR_TITLE,
  EVERY_FIELD,
  LABEL_FIELD,
  LABEL_LENGTH,
  MOVE_DOWN,
  MOVE_UP,
  NEEDS_APPROVAL_NOTICE,
  NOTE_LABEL,
  REMOVE,
  SAVE_VERSION,
  SAY_IT_TO_AUTO,
  SHOWN_NOW_OUTCOME,
  TABLE_LIMIT_FIELD,
  WAITING_BY_YOU,
  WORDS_FIELD,
  partAskAuto,
  partHandle,
  partKinds,
  partMore,
  partRemove,
  partWidths,
  sharedBy,
  tileMenu,
} from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { OpenDashboard } from '../../open/open-dashboard'
import { DashboardEditor } from '../dashboard-editor'
import { AFTER, BEFORE, dragOver, dropOn, fixBoxes, frame, framed, measuredAt, more, openMore, retitle, startDrag } from './in-place-fixtures'

const FETCHED_AT = '2026-12-10T21:02:00Z'
const FIGURES = 'Orders since Monday'
const CHART = 'Tasks by status'
const TABLE = 'Latest orders'
const TITLE = 'Orders and tasks this week'
/** A paragraph is named by its first 60 characters. */
const INTRO = "Orders come from the shop's connected app every hour. Tasks …"
/** The figure the latest `/data` carries: the editor draws its changes with it. */
const SHOWN_FIGURE = '42'
/** A save refused, in the server's words. */
const LABEL_REFUSED = 'A label has 1 to 60 characters.'
/** The worked example laid out by width: its row of two taken apart, a half each. */
const FLAT_ORDER = ['title', 'intro', 'orders_count', 'tasks_chart', 'latest']

function renderOpen() {
  return renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
}

async function openEditor(): Promise<HTMLElement> {
  renderOpen()
  fireEvent.click(await screen.findByRole('button', { name: CHANGE_THIS_DASHBOARD }))
  await screen.findByTestId('frame-orders_count')
  return screen.getByRole('region', { name: EDITOR_TITLE })
}

const chip = (group: string, words: string) => within(screen.getByRole('group', { name: group })).getByRole('button', { name: words })

async function expectMarked(label: string) {
  await waitFor(() => expect(within(screen.getByRole('region', { name: label })).getByText(CHANGED_NOT_SAVED)).toBeInTheDocument())
}

/** The page draws the copy unsaved, with the band, the shown figure, and the draft route not asked. */
async function expectUnsaved(marked: readonly string[]) {
  expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
  for (const label of marked) await expectMarked(label)
  await waitFor(() => expect(within(screen.getByRole('region', { name: FIGURES })).getByText(SHOWN_FIGURE)).toBeInTheDocument())
  expect(api.draftDashboard).not.toHaveBeenCalled()
  expect(api.saveDashboardVersion).not.toHaveBeenCalled()
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  fixBoxes()
  api.getDashboard.mockResolvedValue(readOf())
  api.getDashboardData.mockResolvedValue(dataOf(FETCHED_AT))
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  for (const mock of Object.values(api)) mock.mockReset()
  useDraftStore.getState().clear()
  workspaceState.workspace.role = 'owner'
  screenSize.narrow = false
})

describe('editing in place', () => {
  it('makes the dashboard itself editable, its row laid out by width, with no band and no panel', async () => {
    await openEditor()
    expect(framed()).toEqual(FLAT_ORDER)
    expect(chip(partWidths(FIGURES), 'Half')).toHaveAttribute('aria-pressed', 'true')
    expect(chip(partWidths(FIGURES), 'Full')).toHaveAttribute('aria-pressed', 'false')
    expect(chip(partWidths(TABLE), 'Full')).toHaveAttribute('aria-pressed', 'true')
    expect(within(frame('latest')).getByRole('img', { name: partHandle(TABLE) })).toBeInTheDocument()
    expect(within(frame('latest')).getByRole('button', { name: partAskAuto(TABLE) })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(screen.queryByRole('complementary')).toBeNull()
    expect(api.draftDashboard).not.toHaveBeenCalled()
  })

  it('changes a part’s width with its chips, and the page shows it changed and unsaved', async () => {
    await openEditor()
    fireEvent.click(chip(partWidths(FIGURES), 'Third'))
    await expectUnsaved([FIGURES])
    await waitFor(() => expect(chip(partWidths(FIGURES), 'Third')).toHaveAttribute('aria-pressed', 'true'))
    expect(screen.getByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
  })

  it('changes a chart’s kind with its chips; only a chart has them', async () => {
    await openEditor()
    expect(chip(partKinds(CHART), 'Bars')).toHaveAttribute('aria-pressed', 'true')
    expect(screen.queryByRole('group', { name: partKinds(FIGURES) })).toBeNull()
    fireEvent.click(chip(partKinds(CHART), 'Lines'))
    await expectUnsaved([CHART])
    await waitFor(() => expect(chip(partKinds(CHART), 'Lines')).toHaveAttribute('aria-pressed', 'true'))
  })

  it('changes a tile’s label and a heading’s words by clicking them; Escape keeps the words', async () => {
    await openEditor()
    retitle(TITLE, 'Not kept', WORDS_FIELD, 'Escape')
    expect(screen.queryByRole('textbox', { name: WORDS_FIELD })).toBeNull()
    expect(screen.getByRole('button', { name: TITLE })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    retitle(FIGURES, 'Orders this week', LABEL_FIELD)
    await expectMarked('Orders this week')
    retitle(TITLE, 'This week', WORDS_FIELD)
    expect(await screen.findByRole('button', { name: 'This week' })).toBeInTheDocument()
  })

  it('says why a title is refused on the part, and changes nothing', async () => {
    await openEditor()
    retitle(FIGURES, '', LABEL_FIELD)
    expect(within(frame('orders_count')).getByTestId('part-refused')).toHaveTextContent(LABEL_LENGTH)
    expect(screen.getByRole('button', { name: FIGURES })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('removes a part with its ×, and the page no longer holds it', async () => {
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: partRemove(TABLE) }))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    await waitFor(() => expect(framed()).toEqual(['title', 'intro', 'orders_count', 'tasks_chart']))
    expect(screen.queryByRole('region', { name: TABLE })).toBeNull()
  })
})

describe('moving a part', () => {
  it('drags a part before another: a line shows where, and the copy is unsaved', async () => {
    await openEditor()
    startDrag(TABLE)
    dragOver('orders_count', BEFORE)
    expect(within(frame('orders_count')).getByTestId('drop-line')).toHaveAttribute('data-place', 'before')
    dropOn('orders_count', BEFORE)
    await waitFor(() => expect(framed()).toEqual(['title', 'intro', 'latest', 'orders_count', 'tasks_chart']))
    await expectUnsaved([])
    expect(screen.queryByTestId('drop-line')).toBeNull()
  })

  it('drags a part after another, and a drop on itself changes nothing', async () => {
    await openEditor()
    startDrag(FIGURES)
    dropOn('orders_count', AFTER)
    expect(framed()).toEqual(FLAT_ORDER)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    startDrag(FIGURES)
    dropOn('tasks_chart', AFTER)
    await waitFor(() => expect(framed()).toEqual(['title', 'intro', 'tasks_chart', 'orders_count', 'latest']))
  })

  it('moves a part with Move up and Move down in its More, offered only where it can move', async () => {
    await openEditor()
    const first = await openMore(TITLE)
    expect(within(first).getByRole('button', { name: MOVE_UP })).toBeDisabled()
    fireEvent.click(within(first).getByRole('button', { name: MOVE_DOWN }))
    await waitFor(() => expect(framed()).toEqual(['intro', 'title', 'orders_count', 'tasks_chart', 'latest']))
    await waitFor(() => expect(within(more()).getByRole('button', { name: MOVE_UP })).toBeEnabled())
  })

  it('offers no handle on a dashboard drawn at its narrowest, where More moves a part', async () => {
    vi.stubGlobal('ResizeObserver', measuredAt(400))
    await openEditor()
    expect(screen.queryByRole('img', { name: partHandle(TABLE) })).toBeNull()
    const latest = await openMore(TABLE)
    fireEvent.click(within(latest).getByRole('button', { name: MOVE_UP }))
    await waitFor(() => expect(framed()).toEqual(['title', 'intro', 'orders_count', 'latest', 'tasks_chart']))
  })
})

describe('a part’s More', () => {
  it('changes a table’s rows shown and a figure’s good direction', async () => {
    await openEditor()
    fireEvent.change(within(await openMore(TABLE)).getByRole('combobox', { name: TABLE_LIMIT_FIELD }), { target: { value: '20' } })
    await expectMarked(TABLE)
    fireEvent.click(screen.getByRole('button', { name: partMore(FIGURES) }))
    fireEvent.click(within(await screen.findByTestId('part-more')).getByRole('radio', { name: 'Up' }))
    await expectMarked(FIGURES)
    await waitFor(() => expect(within(more()).getByRole('radio', { name: 'Up' })).toHaveAttribute('aria-checked', 'true'))
  })

  it('changes how often a source refreshes for every tile that shares it, and says how many do', async () => {
    await openEditor()
    const fields = await openMore(FIGURES)
    expect(within(fields).getByTestId('shared-by')).toHaveTextContent(sharedBy(2, 'Shop · List orders'))
    fireEvent.change(within(fields).getByRole('combobox', { name: EVERY_FIELD }), { target: { value: '900' } })
    await expectUnsaved([FIGURES, TABLE])
  })

  it('changes a paragraph’s words', async () => {
    await openEditor()
    const words = within(await openMore(INTRO)).getByRole('textbox', { name: WORDS_FIELD })
    fireEvent.change(words, { target: { value: 'Read every morning.' } })
    fireEvent.blur(words)
    expect(await screen.findByText('Read every morning.', { selector: 'p' })).toBeInTheDocument()
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
  })

  it('has no control that changes a tile’s source: what it shows is said, and said to Auto', async () => {
    await openEditor()
    const fields = await openMore(FIGURES)
    expect(within(fields).queryAllByRole('textbox')).toEqual([])
    expect(within(fields).getAllByRole('combobox').map((box) => box.getAttribute('aria-label'))).toEqual([EVERY_FIELD])
    const shows = within(fields).getByTestId('what-it-shows')
    expect(shows).toHaveTextContent('Shop · List orders')
    expect(shows).toHaveTextContent('The orders, newest first.')
    fireEvent.click(within(shows).getByRole('button', { name: SAY_IT_TO_AUTO }))
    const panel = await screen.findByRole('complementary', { name: CHANGE_A_TILE })
    expect(within(panel).getByRole('heading', { name: FIGURES })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull()
  })

  it('opens as a sheet from the bottom on a narrow screen', async () => {
    screenSize.narrow = true
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: partMore(TABLE) }))
    const sheet = await screen.findByRole('dialog', { name: TABLE })
    expect(within(sheet).getByRole('combobox', { name: TABLE_LIMIT_FIELD })).toBeInTheDocument()
  })
})

describe('Ask Auto', () => {
  it('hands the part’s id to onAskAuto, and does nothing when none is given', async () => {
    const ask = vi.fn()
    const answer = readOf()
    renderWithQuery(
      <DashboardEditor answer={answer} data={undefined} base={WORKED_DOCUMENT} tile={{ ...INERT_TILE, canManage: true }}
        onClose={vi.fn()} onSaved={vi.fn()} onSayToAuto={vi.fn()} onAskAuto={ask} />,
    )
    fireEvent.click(await screen.findByRole('button', { name: partAskAuto(TABLE) }))
    expect(ask).toHaveBeenCalledWith('latest')
    cleanup()
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: partAskAuto(TABLE) }))
    expect(screen.getByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })
})

describe('saving and cancelling', () => {
  async function relabel() {
    await openEditor()
    retitle(FIGURES, 'Orders this week', LABEL_FIELD)
    return screen.findByRole('region', { name: DRAFT })
  }

  it('saves the change, laid out by width, with its note and says it is shown at once', async () => {
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', false, DASHBOARD_ID))
    const band = await relabel()
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    const save = await screen.findByTestId('save-version')
    fireEvent.change(within(save).getByLabelText(NOTE_LABEL), { target: { value: 'A clearer label' } })
    fireEvent.click(within(save).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(SHOWN_NOW_OUTCOME)
    const document = setLabel(flattenRows(WORKED_DOCUMENT).message, 'orders_count', 'Orders this week').message
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, document, 'A clearer label')
    expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull()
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
    expect(screen.getByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
  })

  it('drops the change after asking, and stores nothing', async () => {
    await relabel()
    fireEvent.click(within(screen.getByRole('region', { name: EDITOR_TITLE })).getByRole('button', { name: CANCEL }))
    const ask = await screen.findByRole('alertdialog', { name: DROP_CHANGE_TITLE })
    fireEvent.click(within(ask).getByRole('button', { name: DROP_CHANGE }))
    await waitFor(() => expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(screen.queryByTestId('frame-orders_count')).toBeNull()
    expect(api.saveDashboardVersion).not.toHaveBeenCalled()
  })

  it('closes at once when nothing was changed, laying it out by width included', async () => {
    const editor = await openEditor()
    fireEvent.click(within(editor).getByRole('button', { name: CANCEL }))
    await waitFor(() => expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('alertdialog')).toBeNull()
  })
})

describe('a tile’s menu on the open dashboard', () => {
  it('Remove takes the tile out as an unsaved change', async () => {
    renderOpen()
    fireEvent.keyDown(await screen.findByRole('button', { name: tileMenu(TABLE) }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    fireEvent.click(within(menu).getByRole('menuitem', { name: REMOVE }))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    await waitFor(() => expect(api.draftDashboard).toHaveBeenCalled())
    const [document, dashboardId] = api.draftDashboard.mock.calls[0]
    expect(dashboardId).toBe(DASHBOARD_ID)
    expect(document.createSurface.components.map((part: { id: string }) => part.id)).not.toContain('latest')
  })
})
