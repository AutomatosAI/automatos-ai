/**
 * PRD-300 US-230 to US-232, D24 — editing in place on a dashboard with two sections. A section's parts are framed
 * inside its frame (its row laid out by width); a section is added with its title at the end, retitled by clicking
 * its title, and holds what "Add to this section" adds, never a section. A part is dragged into a section (dropped on
 * its body) and out of one (dropped beside a part outside it); a section never goes into another, and the refusal is
 * said on the part it was dropped on. Move up and Move down take a part into and out of a section, and are offered
 * only where the move would be made. Removing a section asks first, naming how many tiles go with it. A list's items
 * shown and a typed target change the copy; a target that is not a number is refused with its sentence. A save the
 * server refuses says the server's sentence. `apiClient` and the workspace are mocked as the editor's other tests do;
 * the dashboard is drawn by the real surface.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'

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
// The title, with what is drawn beside it (Edit and the "⋯" menu).
vi.mock('@/components/shared/page-header', () => ({
  PageHeader: ({ title, actions }: { title: string; actions?: ReactNode }) => (
    <header>
      <h1>{title}</h1>
      {actions}
    </header>
  ),
}))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { LiveSurface } = await import('@/components/dashboards/tiles/live-surface')
  return { DashboardSurface: LiveSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { draftAnswerOf, refusal } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import { dataOf, readOf } from '@/components/dashboards/open/__tests__/open-fixtures'
import { DASHBOARD_ID, TASKS_STATE, orderState } from '@/lib/dashboards/__tests__/fixtures'
import { GROUPED_DOCUMENT } from '@/lib/dashboards/__tests__/section-fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import {
  ADD_BUTTON,
  ADD_SECTION,
  ADD_TO_DASHBOARD,
  ADD_TO_SECTION,
  CHANGED_NOT_SAVED,
  DRAFT,
  KEEP_SECTION,
  LIST_LIMIT_FIELD,
  MOVE_DOWN,
  MOVE_UP,
  NEW_SECTION_TITLE,
  REMOVE_SECTION,
  SAVE_VERSION,
  SECTION_IN_SECTION,
  SECTION_KEEPS_ONE,
  TARGET_FIELD,
  TARGET_FROM_SOURCE,
  TARGET_NOT_A_NUMBER,
  TITLE_FIELD,
  removeSectionTitle,
  sectionGoesWith,
} from '@/lib/dashboards/labels'
import { EDIT } from '@/lib/dashboards/labels-at-rest'
import { partRemove } from '@/lib/dashboards/labels-in-place'
import type { PageMessage } from '@/lib/dashboards/types'

import { OpenDashboard } from '../../open/open-dashboard'
import { AFTER, INTO, dragOver, dropOn, fixBoxes, frame, framed, more, openMore, refusedOn, retitle, startDrag } from './in-place-fixtures'

const FETCHED_AT = '2026-12-10T21:02:00Z'
/** A save refused, in the server's words. */
const NESTED_REFUSED = 'A section cannot hold another section.'
const ORDERS = 'Orders'
const WEEK = 'This week'
const NOTE = 'Read every morning.'
/** The grouped dashboard laid out by width: the row in "Orders" taken apart. */
const FLAT_ORDER = ['title', 'orders', 'orders_count', 'month', 'latest_list', 'note', 'week', 'tasks_chart']

/** The grouped dashboard as the read answers it: its document, and its message with the figures. */
const GROUPED_MESSAGE: PageMessage = {
  ...GROUPED_DOCUMENT,
  createSurface: { ...GROUPED_DOCUMENT.createSurface, dataModel: { feeds: { orders: orderState(42), tasks: TASKS_STATE } } },
}

async function openEditor(): Promise<void> {
  renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
  fireEvent.click(await screen.findByRole('button', { name: EDIT }))
  await screen.findByTestId('frame-tasks_chart')
}

function choose(add: HTMLElement, label: string, choice: string) {
  fireEvent.change(within(add).getByRole('combobox', { name: label }), { target: { value: choice } })
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  fixBoxes()
  api.getDashboard.mockResolvedValue(readOf({ document: GROUPED_DOCUMENT, messages: [GROUPED_MESSAGE] }))
  api.getDashboardData.mockResolvedValue(dataOf(FETCHED_AT))
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  for (const mock of Object.values(api)) mock.mockReset()
  useDraftStore.getState().clear()
})

describe('a section, edited in place', () => {
  it('frames its parts inside its own frame, its row laid out by width, with no band', async () => {
    await openEditor()
    expect(framed()).toEqual(FLAT_ORDER)
    expect(framed('orders')).toEqual(['orders_count', 'month', 'latest_list'])
    expect(framed('week')).toEqual(['tasks_chart'])
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('takes a part dropped on its body, at its end, and marks itself while the part is over it', async () => {
    await openEditor()
    startDrag(NOTE)
    dragOver('week', INTO)
    expect(frame('week')).toHaveAttribute('data-drop', 'into')
    dropOn('week', INTO)
    await waitFor(() => expect(framed('week')).toEqual(['tasks_chart', 'note']))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
  })

  it('lets a part out when it is dropped beside a part outside it', async () => {
    await openEditor()
    startDrag('Latest orders')
    dropOn('note', AFTER)
    await waitFor(() => expect(framed()).toEqual(['title', 'orders', 'orders_count', 'month', 'note', 'latest_list', 'week', 'tasks_chart']))
    expect(framed('orders')).toEqual(['orders_count', 'month'])
  })

  it('never takes another section, and says why on the section it was dropped on', async () => {
    await openEditor()
    startDrag(WEEK)
    dropOn('orders', INTO)
    expect(refusedOn('orders')).toHaveTextContent(SECTION_IN_SECTION)
    expect(framed()).toEqual(FLAT_ORDER)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('moves a paragraph into the section above it and out again, with Move up and Move down', async () => {
    await openEditor()
    fireEvent.click(within(await openMore(NOTE)).getByRole('button', { name: MOVE_UP }))
    await waitFor(() => expect(framed('orders')).toEqual(['orders_count', 'month', 'latest_list', 'note']))
    await waitFor(() => expect(within(more()).getByRole('button', { name: MOVE_DOWN })).toBeEnabled())
    fireEvent.click(within(more()).getByRole('button', { name: MOVE_DOWN }))
    await waitFor(() => expect(framed()).toEqual(FLAT_ORDER))
  })

  it('offers no move that would leave a section empty, and says why a section keeps its last part', async () => {
    await openEditor()
    const chart = await openMore('Tasks by status')
    expect(within(chart).getByRole('button', { name: MOVE_UP })).toBeDisabled()
    expect(within(chart).getByRole('button', { name: MOVE_DOWN })).toBeDisabled()
    fireEvent.click(screen.getByRole('button', { name: partRemove('Tasks by status') }))
    expect(refusedOn('tasks_chart')).toHaveTextContent(SECTION_KEEPS_ONE)
    expect(frame('tasks_chart')).toBeInTheDocument()
  })
})

describe('adding, retitling and removing a section', () => {
  it('adds a section with the title typed, holding one paragraph, at the end', async () => {
    await openEditor()
    const add = screen.getByTestId('editor-add')
    choose(add, ADD_TO_DASHBOARD, 'section')
    const title = within(add).getByRole('textbox', { name: TITLE_FIELD })
    expect(title).toHaveValue(NEW_SECTION_TITLE)
    fireEvent.change(title, { target: { value: 'Money' } })
    fireEvent.click(within(add).getByRole('button', { name: ADD_BUTTON }))
    await waitFor(() => expect(framed().slice(-2)).toEqual(['section_1', 'text_1']))
    expect(screen.getByRole('button', { name: 'Money' })).toBeInTheDocument()
  })

  it('changes a section’s title by clicking it, and adds inside it everything but a section', async () => {
    await openEditor()
    retitle(WEEK, 'Next week', TITLE_FIELD)
    expect(await screen.findByRole('region', { name: 'Next week' })).toBeInTheDocument()
    const inside = within(await openMore('Next week')).getByTestId('section-add-week')
    expect(within(inside).getAllByRole('option').map((option) => option.textContent)).not.toContain(ADD_SECTION)
    choose(inside, ADD_TO_SECTION, 'heading')
    fireEvent.click(within(inside).getByRole('button', { name: ADD_BUTTON }))
    await waitFor(() => expect(framed('week')).toEqual(['tasks_chart', 'heading_1']))
  })

  it('asks before removing a section, naming how many tiles go with it, and Keep it keeps it', async () => {
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: partRemove(ORDERS) }))
    const ask = await screen.findByRole('alertdialog', { name: removeSectionTitle(ORDERS) })
    expect(ask).toHaveTextContent(sectionGoesWith(3))
    fireEvent.click(within(ask).getByRole('button', { name: KEEP_SECTION }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(framed()).toEqual(FLAT_ORDER)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('removes the section with everything in it once asked', async () => {
    await openEditor()
    fireEvent.click(screen.getByRole('button', { name: partRemove(ORDERS) }))
    const ask = await screen.findByRole('alertdialog', { name: removeSectionTitle(ORDERS) })
    fireEvent.click(within(ask).getByRole('button', { name: REMOVE_SECTION }))
    await waitFor(() => expect(framed()).toEqual(['title', 'note', 'week', 'tasks_chart']))
  })

  it('says the server’s sentence when it refuses the saved version', async () => {
    api.saveDashboardVersion.mockRejectedValue(refusal(422, NESTED_REFUSED))
    await openEditor()
    retitle(WEEK, 'Next week', TITLE_FIELD)
    const band = await screen.findByRole('region', { name: DRAFT })
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    fireEvent.click(within(await screen.findByTestId('save-version')).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByText(NESTED_REFUSED)).toBeInTheDocument()
  })
})

describe('a list’s items shown and a target', () => {
  it('changes how many items a list shows', async () => {
    await openEditor()
    const items = within(await openMore('Latest orders')).getByRole('combobox', { name: LIST_LIMIT_FIELD })
    expect(items).toHaveValue('5')
    fireEvent.change(items, { target: { value: '20' } })
    await waitFor(() => expect(within(screen.getByRole('region', { name: 'Latest orders' })).getByText(CHANGED_NOT_SAVED)).toBeInTheDocument())
  })

  it('says a target comes from a source, replaces it with a number typed, and refuses what is not a number', async () => {
    await openEditor()
    const month = await openMore('Orders this month')
    expect(within(month).getByTestId('target-from-source')).toHaveTextContent(TARGET_FROM_SOURCE)
    const typed = within(month).getByRole('textbox', { name: TARGET_FIELD })
    fireEvent.change(typed, { target: { value: '1,500 kg' } })
    fireEvent.blur(typed)
    expect(within(more()).getByTestId('more-refused')).toHaveTextContent(TARGET_NOT_A_NUMBER)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    const again = within(more()).getByRole('textbox', { name: TARGET_FIELD })
    fireEvent.change(again, { target: { value: '1500' } })
    fireEvent.blur(again)
    await waitFor(() => expect(within(more()).getByRole('textbox', { name: TARGET_FIELD })).toHaveValue('1500'))
    expect(within(more()).queryByTestId('target-from-source')).toBeNull()
    expect(within(more()).queryByTestId('more-refused')).toBeNull()
  })
})
