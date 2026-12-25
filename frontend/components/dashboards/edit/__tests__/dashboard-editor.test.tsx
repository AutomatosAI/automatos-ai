/**
 * PRD-300 US-215, D24 and the page at rest (owner's decision of 12 Dec 2026) — changing a dashboard by hand, in place.
 * Edit, beside the title, turns the open dashboard itself editable: the parts of an older dashboard laid out in rows are laid out by width, and that alone draws no
 * band. Each part's frame carries its width chips, a chart's kind chooser, Remove, More and Ask Auto; a title changes by
 * clicking it; a part is dragged to its place, before or after another; "More" holds the less common fields and Move up
 * and Move down. Each change makes a copy that the page draws with the shown figures and the changed parts marked,
 * unsaved, without asking the draft route. A refused edit says why and changes nothing. No control changes a tile's
 * source: More says what it shows and that Ask Auto changes it. Saving with a note says the outcome (shown at once, or
 * waiting) and ends editing; Done drops the change after asking, and ends editing at once when nothing was changed. A
 * tile's menu at rest holds How this is made, Ask Auto about this tile (editing, with the tile attached) and Remove
 * (the tile taken out as an unsaved change, edited), and no Change.
 *
 * The editor and the "Tell Auto" bar are joined: the bar stays under the editor, the frame's Ask Auto attaches its
 * part to it, and a sentence sent while editing leaves the editor keeping the change made by hand as the unsaved
 * change, then starts from it (Undo goes back to it, and the editor opens again from it). `apiClient` and the workspace are mocked as the neighbouring
 * tests do, and the turn at `describeDashboard`'s seam; the dashboard is drawn by the real surface.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

import type { DescribeFn } from '@/components/dashboards/draft/__tests__/draft-fixtures'

const api = vi.hoisted(() => ({
  getDashboard: vi.fn(),
  getDashboardData: vi.fn(),
  getDashboardVersion: vi.fn(),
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
const describeTurn = vi.hoisted(() => vi.fn<DescribeFn>())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('sonner', () => ({ toast: { success: vi.fn(), error: vi.fn() } }))
vi.mock('next/navigation', () => ({ notFound: vi.fn(), useRouter: () => ({ push: vi.fn() }), usePathname: () => '/dashboards/one' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => screenSize.narrow, useIsMobile: () => screenSize.narrow }))
// The title, with what is drawn beside it (Edit and the "⋯" menu).
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => (
    <header>
      <h1>{title}</h1>
      {actions}
    </header>
  ),
}))
vi.mock('@/lib/dashboards/describe', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/dashboards/describe')>()),
  describeDashboard: describeTurn,
}))
// The kind chooser's select, as a native one (./select-mock.tsx).
vi.mock('@/components/ui/select', async () => (await import('./select-mock')).NATIVE_SELECT)
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { LiveSurface } = await import('@/components/dashboards/tiles/live-surface')
  return { DashboardSurface: LiveSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { draftAnswerOf, holdTurn, refusal, savedChange, settled } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import { dataOf, readOf } from '@/components/dashboards/open/__tests__/open-fixtures'
import { DASHBOARD_ID, RECORD, SHOWN_VERSION, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { CHART_KIND_GROUPS } from '@/lib/a2ui/chart-kinds'
import { setLabel, setTableLimit } from '@/lib/dashboards/edit'
import {
  ASK_AUTO_LINE,
  CHANGED_NOT_SAVED,
  DISCARD,
  DRAFT,
  DROP_CHANGE,
  DROP_CHANGE_TITLE,
  EDITOR_TITLE,
  EVERY_FIELD,
  HOW_THIS_IS_MADE,
  LABEL_FIELD,
  LABEL_LENGTH,
  MOVE_DOWN,
  MOVE_UP,
  NEEDS_APPROVAL_NOTICE,
  NOTE_LABEL,
  REMOVE,
  SAVE_VERSION,
  SHOWN_NOW_OUTCOME,
  TABLE_LIMIT_FIELD,
  WAITING_BY_YOU,
  CHART_KIND_WORDS,
  WORDS_FIELD,
  sharedBy,
  tileMenu,
} from '@/lib/dashboards/labels'
import { KIND_NEEDS_PAIRS } from '@/lib/dashboards/labels-charts'
import { DONE, EDIT } from '@/lib/dashboards/labels-at-rest'
import {
  BAR_COLOUR_WORDS,
  partAskAuto,
  partBarColours,
  partHandle,
  partKinds,
  partMore,
  partRemove,
  partWidths,
  NEWER_WHILE_EDITING,
} from '@/lib/dashboards/labels-in-place'
import {
  ASK_AUTO_ABOUT_TILE,
  ATTACH_A_TILE,
  MARK_CHANGED,
  TELL_AUTO,
  TELL_AUTO_REGION,
  UNDO,
  detachTile,
} from '@/lib/dashboards/labels-tell-auto'
import type { PageMessage } from '@/lib/dashboards/types'
import { flattenRows } from '@/lib/dashboards/width-edit'

import { OpenDashboard } from '../../open/open-dashboard'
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
  fireEvent.click(await screen.findByRole('button', { name: EDIT }))
  await screen.findByTestId('frame-orders_count')
  return screen.getByRole('region', { name: EDITOR_TITLE })
}

const chip = (group: string, words: string) => within(screen.getByRole('group', { name: group })).getByRole('button', { name: words })
/** A chart's kind chooser. */
const kindOf = (name: string) => within(screen.getByRole('group', { name: partKinds(name) })).getByRole('combobox') as HTMLSelectElement
const pickKind = (name: string, kind: string) => fireEvent.change(kindOf(name), { target: { value: kind } })

/** The bar's field. */
function field(): HTMLTextAreaElement {
  const box = screen.getByLabelText(TELL_AUTO)
  if (!(box instanceof HTMLTextAreaElement)) throw new Error('the bar has no field')
  return box
}

function say(sentence: string) {
  fireEvent.change(field(), { target: { value: sentence } })
  fireEvent.keyDown(field(), { key: 'Enter' })
}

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

afterEach(async () => {
  cleanup()
  // A test may end while a turn is open: the unmount stops it, and its ending runs before the store is cleared.
  await settled()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  for (const mock of Object.values(api)) mock.mockReset()
  describeTurn.mockReset()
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

  it('changes a chart’s kind with its chooser of fifteen kinds; only a chart has one', async () => {
    await openEditor()
    expect(kindOf(CHART).value).toBe('bar')
    expect(within(kindOf(CHART)).getAllByRole('option').map((option) => option.textContent)).toEqual(
      CHART_KIND_GROUPS.flatMap((group) => group.kinds.map((kind) => CHART_KIND_WORDS[kind])),
    )
    expect(screen.queryByRole('group', { name: partKinds(FIGURES) })).toBeNull()
    pickKind(CHART, 'pie')
    await expectUnsaved([CHART])
    await waitFor(() => expect(kindOf(CHART).value).toBe('pie'))
  })

  it('refuses a kind the chart’s data does not fit, says why on the part, and changes nothing', async () => {
    await openEditor()
    pickKind(CHART, 'scatter')
    await waitFor(() => expect(within(frame('tasks_chart')).getByTestId('part-refused')).toHaveTextContent(KIND_NEEDS_PAIRS))
    // The page's own sentence, in a person's words: never the server's, which names a feed for Auto.
    expect(within(frame('tasks_chart')).getByTestId('part-refused')).not.toHaveTextContent(/\bfeed\b/i)
    expect(kindOf(CHART).value).toBe('bar')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('colours each bar of a bar chart with its colour chips, beside the kind; a kind but bars hides them and keeps the choice', async () => {
    await openEditor()
    expect(chip(partBarColours(CHART), BAR_COLOUR_WORDS.one)).toHaveAttribute('aria-pressed', 'true')
    expect(screen.queryByRole('group', { name: partBarColours(FIGURES) })).toBeNull()
    fireEvent.click(chip(partBarColours(CHART), BAR_COLOUR_WORDS.each))
    await expectUnsaved([CHART])
    await waitFor(() => expect(chip(partBarColours(CHART), BAR_COLOUR_WORDS.each)).toHaveAttribute('aria-pressed', 'true'))
    pickKind(CHART, 'line')
    await waitFor(() => expect(screen.queryByRole('group', { name: partBarColours(CHART) })).toBeNull())
    pickKind(CHART, 'bar')
    await waitFor(() => expect(chip(partBarColours(CHART), BAR_COLOUR_WORDS.each)).toHaveAttribute('aria-pressed', 'true'))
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
    // A person closes one More before opening another (a click elsewhere ends it). `fireEvent.click` alone skips that
    // pointer-down, and the table's popover handing focus back to its button would then dismiss the figure's new one.
    fireEvent.keyDown(more(), { key: 'Escape' })
    await waitFor(() => expect(screen.queryByTestId('part-more')).toBeNull())
    fireEvent.click(within(await openMore(FIGURES)).getByRole('radio', { name: 'Up' }))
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

  it('has no control that changes a tile’s source: what it shows is said, and that Ask Auto changes it', async () => {
    await openEditor()
    const fields = await openMore(FIGURES)
    expect(within(fields).queryAllByRole('textbox')).toEqual([])
    expect(within(fields).getAllByRole('combobox').map((box) => box.getAttribute('aria-label'))).toEqual([EVERY_FIELD])
    const shows = within(fields).getByTestId('what-it-shows')
    expect(shows).toHaveTextContent('Shop · List orders')
    expect(shows).toHaveTextContent('The orders, newest first.')
    expect(shows).toHaveTextContent(ASK_AUTO_LINE)
    expect(within(shows).queryAllByRole('button')).toEqual([])
  })

  it('opens as a sheet from the bottom on a narrow screen', async () => {
    screenSize.narrow = true
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: partMore(TABLE) }))
    const sheet = await screen.findByRole('dialog', { name: TABLE })
    expect(within(sheet).getByRole('combobox', { name: TABLE_LIMIT_FIELD })).toBeInTheDocument()
  })
})

describe('the editor and the Tell Auto bar', () => {
  it('keeps the bar under the editor; a frame’s Ask Auto attaches its part to it, and the editor stays', async () => {
    await openEditor()
    expect(screen.getByRole('region', { name: TELL_AUTO_REGION })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: ATTACH_A_TILE })).toBeNull()
    fireEvent.click(within(frame('latest')).getByRole('button', { name: partAskAuto(TABLE) }))
    expect(await screen.findByTestId('attached-tiles')).toHaveTextContent(TABLE)
    expect(screen.getByRole('button', { name: detachTile(TABLE) })).toBeInTheDocument()
    await waitFor(() => expect(field()).toHaveFocus())
    expect(screen.getByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('sends a sentence by leaving the editor, keeping the change made by hand, and starts from it', async () => {
    const turn = holdTurn(describeTurn)
    await openEditor()
    retitle(FIGURES, 'Orders this week', LABEL_FIELD)
    await expectMarked('Orders this week')
    fireEvent.click(within(frame('latest')).getByRole('button', { name: partAskAuto(TABLE) }))
    say('Show the top 5 only')
    await waitFor(() => expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull())
    const byHand = setLabel(flattenRows(WORKED_DOCUMENT).message, 'orders_count', 'Orders this week').message
    expect(useDraftStore.getState().held?.draft.document).toEqual(byHand)
    expect(turn.requests()[0].dashboard).toEqual({ id: DASHBOARD_ID, title: RECORD.title, tileLabels: [TABLE] })
    // The change made by hand goes beside the sentence, so Auto reads it and not the saved version.
    expect(turn.requests()[0].heldDocument).toEqual(byHand)
    // Still editing while Auto works: Done, and no Edit.
    expect(screen.getByRole('button', { name: DONE })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: EDIT })).toBeNull()

    const answered = setTableLimit(byHand, 'latest', 5).message
    const draft = { title: RECORD.title, described_as: RECORD.described_as, document: answered, dashboard_id: DASHBOARD_ID }
    await turn.play((handlers) => handlers.onDraft(draft))
    await turn.end({ kind: 'drafted', draft })
    await waitFor(() => expect(within(screen.getByRole('region', { name: TABLE })).getByText(MARK_CHANGED)).toBeInTheDocument())
    expect(screen.getByRole('region', { name: 'Orders this week' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: UNDO }))
    await waitFor(() => expect(useDraftStore.getState().held?.draft.document).toEqual(byHand))
    expect(field()).toHaveValue('Show the top 5 only')
    // Nothing waits for Keep or Undo now: the editor opens again, from the change made by hand.
    expect(await screen.findByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(await screen.findByTestId('frame-orders_count')).toBeInTheDocument()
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
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, document, 'A clearer label', SHOWN_VERSION)
    // Saving ends editing: the editor and the Tell Auto bar go.
    expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull()
    expect(screen.queryByRole('region', { name: TELL_AUTO_REGION })).toBeNull()
    expect(screen.getByRole('button', { name: EDIT })).toBeInTheDocument()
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

  it('Done drops the change after asking, stores nothing, and ends editing', async () => {
    await relabel()
    fireEvent.click(screen.getByRole('button', { name: DONE }))
    const ask = await screen.findByRole('alertdialog', { name: DROP_CHANGE_TITLE })
    fireEvent.click(within(ask).getByRole('button', { name: DROP_CHANGE }))
    await waitFor(() => expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(screen.queryByTestId('frame-orders_count')).toBeNull()
    expect(screen.queryByRole('region', { name: TELL_AUTO_REGION })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
    expect(api.saveDashboardVersion).not.toHaveBeenCalled()
  })

  it('the band’s Discard asks first too, then ends editing', async () => {
    const band = await relabel()
    fireEvent.click(within(band).getByRole('button', { name: DISCARD }))
    const ask = await screen.findByRole('alertdialog', { name: DROP_CHANGE_TITLE })
    fireEvent.click(within(ask).getByRole('button', { name: DROP_CHANGE }))
    await waitFor(() => expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('region', { name: TELL_AUTO_REGION })).toBeNull()
    expect(screen.getByRole('button', { name: EDIT })).toBeInTheDocument()
  })

  it('Done ends editing at once when nothing was changed, laying it out by width included', async () => {
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: DONE }))
    await waitFor(() => expect(screen.queryByRole('region', { name: EDITOR_TITLE })).toBeNull())
    expect(screen.queryByRole('alertdialog')).toBeNull()
    expect(screen.queryByRole('region', { name: TELL_AUTO_REGION })).toBeNull()
  })
})

describe('a tile’s menu on the dashboard at rest', () => {
  it('holds How this is made, Ask Auto about this tile and Remove, and no Change; Ask Auto starts editing with the tile attached', async () => {
    renderOpen()
    fireEvent.keyDown(await screen.findByRole('button', { name: tileMenu(TABLE) }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    expect(within(menu).getAllByRole('menuitem').map((item) => item.textContent)).toEqual([HOW_THIS_IS_MADE, ASK_AUTO_ABOUT_TILE, REMOVE])
    fireEvent.click(within(menu).getByRole('menuitem', { name: ASK_AUTO_ABOUT_TILE }))
    expect(await screen.findByTestId('attached-tiles')).toHaveTextContent(TABLE)
    expect(screen.getByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: TELL_AUTO_REGION })).toBeInTheDocument()
  })

  it('Remove takes the tile out as an unsaved change, and the dashboard is edited from it', async () => {
    renderOpen()
    fireEvent.keyDown(await screen.findByRole('button', { name: tileMenu(TABLE) }), { key: 'Enter' })
    const menu = await screen.findByRole('menu')
    fireEvent.click(within(menu).getByRole('menuitem', { name: REMOVE }))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    const held = useDraftStore.getState().held
    expect(held?.draft.dashboard_id).toBe(DASHBOARD_ID)
    expect(held?.draft.document.createSurface.components.map((part) => part.id)).not.toContain('latest')
    expect(await screen.findByRole('region', { name: EDITOR_TITLE })).toBeInTheDocument()
    expect(screen.queryByTestId('frame-latest')).toBeNull()
    expect(screen.getByRole('button', { name: DONE })).toBeInTheDocument()
  })
})

describe('a version someone else saves while this one is edited', () => {
  it('is never shown as the person’s own change, and the editor says at once that it was saved', async () => {
    const { client } = renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
    fireEvent.click(await screen.findByRole('button', { name: EDIT }))
    await screen.findByTestId('frame-orders_count')
    const theirs = setLabel(WORKED_DOCUMENT, 'orders_count', 'Orders, as Ben has them').message
    api.getDashboard.mockResolvedValue(readOf({ shown_version: 'v-theirs', document: theirs }))
    await client.invalidateQueries()
    expect(await screen.findByText(NEWER_WHILE_EDITING)).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('is not saved over by a sentence to Auto: the change stays held as made from the version the editor started from', async () => {
    const turn = holdTurn(describeTurn)
    api.getDashboardVersion.mockResolvedValue({ version: SHOWN_VERSION, status: 'replaced', document: WORKED_DOCUMENT })
    const { client } = renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
    fireEvent.click(await screen.findByRole('button', { name: EDIT }))
    await screen.findByTestId('frame-orders_count')
    retitle(FIGURES, 'Orders this week', LABEL_FIELD)
    await expectMarked('Orders this week')
    const theirs = setLabel(WORKED_DOCUMENT, 'tasks_chart', 'Tasks, as Ben has them').message
    api.getDashboard.mockResolvedValue(readOf({ shown_version: 'v-theirs', document: theirs }))
    await client.invalidateQueries()
    await screen.findByText(NEWER_WHILE_EDITING)

    say('Show the top 5 only')
    await waitFor(() => expect(turn.requests()).toHaveLength(1))
    const byHand = useDraftStore.getState().held
    expect(byHand?.baseVersion).toBe(SHOWN_VERSION)
    if (byHand === null) throw new Error('the change made by hand is not held')

    const draft = { ...byHand.draft, document: setTableLimit(byHand.draft.document, 'latest', 5).message }
    await turn.play((handlers) => handlers.onDraft(draft))
    await turn.end({ kind: 'drafted', draft })
    expect(useDraftStore.getState().held?.draft.document).toEqual(draft.document)
    expect(useDraftStore.getState().held?.baseVersion).toBe(SHOWN_VERSION)
  })
})

describe('leaving with a change made by hand', () => {
  // jsdom does not navigate: the link stops the click itself, after the guard's capture listener has seen it.
  const stop = (event: { preventDefault: () => void }) => event.preventDefault()
  it('asks first when the person follows a link to another page', async () => {
    renderWithQuery(
      <>
        <OpenDashboard id={DASHBOARD_ID} />
        <a href="/dashboards/another" onClick={stop}>Another dashboard</a>
      </>,
    )
    fireEvent.click(await screen.findByRole('button', { name: EDIT }))
    await screen.findByTestId('frame-orders_count')
    retitle(FIGURES, 'Orders this week', LABEL_FIELD)
    await screen.findByRole('region', { name: DRAFT })
    fireEvent.click(screen.getByRole('link', { name: 'Another dashboard' }))
    expect(await screen.findByTestId('leave-dialog')).toBeInTheDocument()
    expect(api.saveDashboardVersion).not.toHaveBeenCalled()
  })

  it('lets the person go without asking while nothing was changed by hand', async () => {
    renderWithQuery(
      <>
        <OpenDashboard id={DASHBOARD_ID} />
        <a href="/dashboards/another" onClick={stop}>Another dashboard</a>
      </>,
    )
    fireEvent.click(await screen.findByRole('button', { name: EDIT }))
    await screen.findByTestId('frame-orders_count')
    fireEvent.click(screen.getByRole('link', { name: 'Another dashboard' }))
    expect(screen.queryByTestId('leave-dialog')).toBeNull()
  })
})
