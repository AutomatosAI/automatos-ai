/**
 * PRD-300 US-230 to US-232 — the editor's controls for the three parts Wave 2b adds, on a dashboard with two
 * sections. A section's parts sit under its row, which folds them; a section is added with its title and retitled; a
 * part goes into and out of a section with Move up and Move down; a section moves with everything in it; removing
 * one asks first, naming how many tiles go with it; a list's items shown and a typed target change the copy, and a
 * target that is not a number is refused with its sentence. The editor offers no section inside a section, and a
 * save the server refuses says the server's sentence. `apiClient` and the workspace are mocked as the editor's
 * other tests do; Tiles' surface is a stand-in that says what it was handed.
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
  CHANGE_THIS_DASHBOARD,
  DRAFT,
  EDITOR_TITLE,
  HIDE_ITS_PARTS,
  KEEP_SECTION,
  LIST_LIMIT_FIELD,
  MOVE_DOWN,
  MOVE_UP,
  NEW_SECTION_TITLE,
  REMOVE,
  REMOVE_SECTION,
  SAVE_VERSION,
  SECTION_KEEPS_ONE,
  SHOW_ITS_PARTS,
  TARGET_FIELD,
  TARGET_FROM_SOURCE,
  TARGET_NOT_A_NUMBER,
  TITLE_FIELD,
  removeSectionTitle,
  sectionGoesWith,
} from '@/lib/dashboards/labels'
import type { PageMessage } from '@/lib/dashboards/types'

import { OpenDashboard } from '../../open/open-dashboard'

const FETCHED_AT = '2026-12-10T21:02:00Z'
/** A save refused, in the server's words. */
const NESTED_REFUSED = 'A section cannot hold another section.'

/** The grouped dashboard as the read answers it: its document, and its message with the figures. */
const GROUPED_MESSAGE: PageMessage = {
  ...GROUPED_DOCUMENT,
  createSurface: { ...GROUPED_DOCUMENT.createSurface, dataModel: { feeds: { orders: orderState(42), tasks: TASKS_STATE } } },
}

async function openEditor(): Promise<HTMLElement> {
  renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
  fireEvent.click(await screen.findByRole('button', { name: CHANGE_THIS_DASHBOARD }))
  return screen.findByRole('complementary', { name: EDITOR_TITLE })
}

const row = (id: string) => screen.getByTestId(`editor-row-${id}`)
const listed = () => within(screen.getByTestId('editor-list')).getAllByRole('listitem').map((item) => item.getAttribute('data-testid'))
const order = () => screen.getByTestId('surface-order').textContent ?? ''
const parts = () => (screen.getByTestId('surface-parts').textContent ?? '').split(' ')

function openPart(id: string): HTMLElement {
  fireEvent.click(within(row(id)).getByRole('button', { expanded: false }))
  return row(id)
}

function commit(field: HTMLElement, value: string) {
  fireEvent.change(field, { target: { value } })
  fireEvent.blur(field)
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
  api.getDashboard.mockResolvedValue(readOf({ document: GROUPED_DOCUMENT, messages: [GROUPED_MESSAGE] }))
  api.getDashboardData.mockResolvedValue(dataOf(FETCHED_AT))
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const mock of Object.values(api)) mock.mockReset()
  useDraftStore.getState().clear()
})

describe('a section in the editor’s list', () => {
  it('lists its parts under its row, and its row folds them away and back', async () => {
    await openEditor()
    expect(listed()).toEqual([
      'editor-row-title', 'editor-row-orders', 'editor-row-figures', 'editor-row-orders_count', 'editor-row-month',
      'editor-row-latest_list', 'editor-row-note', 'editor-row-week', 'editor-row-tasks_chart',
    ])
    expect(row('figures')).toHaveClass('ml-7')
    expect(row('month')).toHaveClass('ml-14')
    fireEvent.click(within(row('orders')).getByRole('button', { name: HIDE_ITS_PARTS }))
    expect(listed()).toEqual(['editor-row-title', 'editor-row-orders', 'editor-row-note', 'editor-row-week', 'editor-row-tasks_chart'])
    const show = within(row('orders')).getByRole('button', { name: SHOW_ITS_PARTS })
    expect(show).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(show)
    expect(listed()).toHaveLength(9)
  })

  it('moves a paragraph into the section above it and out again, with Move up and Move down', async () => {
    await openEditor()
    fireEvent.click(within(row('note')).getByRole('button', { name: MOVE_UP }))
    await waitFor(() => expect(order()).toBe('title orders week'))
    expect(row('note')).toHaveClass('ml-7')
    fireEvent.click(within(row('note')).getByRole('button', { name: MOVE_DOWN }))
    await waitFor(() => expect(order()).toBe('title orders note week'))
    expect(row('note')).not.toHaveClass('ml-7')
  })

  it('moves a section with everything in it, and never into another section', async () => {
    await openEditor()
    fireEvent.click(within(row('orders')).getByRole('button', { name: MOVE_DOWN }))
    await waitFor(() => expect(order()).toBe('title note orders week'))
    fireEvent.click(within(row('orders')).getByRole('button', { name: MOVE_DOWN }))
    await waitFor(() => expect(order()).toBe('title note week orders'))
    expect(listed().slice(-5)).toEqual([
      'editor-row-orders', 'editor-row-figures', 'editor-row-orders_count', 'editor-row-month', 'editor-row-latest_list',
    ])
    expect(within(row('orders')).getByRole('button', { name: MOVE_DOWN })).toBeDisabled()
  })

  it('offers no move that would leave a section empty, and says why a section keeps its last part', async () => {
    const editor = await openEditor()
    expect(within(row('tasks_chart')).getByRole('button', { name: MOVE_UP })).toBeDisabled()
    expect(within(row('tasks_chart')).getByRole('button', { name: MOVE_DOWN })).toBeDisabled()
    fireEvent.click(within(row('tasks_chart')).getByRole('button', { name: REMOVE }))
    expect(within(editor).getByTestId('editor-refused')).toHaveTextContent(SECTION_KEEPS_ONE)
    expect(row('tasks_chart')).toBeInTheDocument()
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
    await waitFor(() => expect(order()).toBe('title orders note week section_1'))
    expect(row('section_1')).toHaveTextContent('Money')
    expect(parts()).toContain('text_1')
  })

  it('changes a section’s title, and adds inside it everything but a section', async () => {
    await openEditor()
    const week = openPart('week')
    commit(within(week).getByRole('textbox', { name: TITLE_FIELD }), 'Next week')
    await waitFor(() => expect(row('week')).toHaveTextContent('Next week'))
    const inside = screen.getByTestId('section-add-week')
    const choices = within(inside).getAllByRole('option').map((option) => option.textContent)
    expect(choices).not.toContain(ADD_SECTION)
    choose(inside, ADD_TO_SECTION, 'heading')
    fireEvent.click(within(inside).getByRole('button', { name: ADD_BUTTON }))
    await waitFor(() => expect(listed().at(-1)).toBe('editor-row-heading_1'))
    expect(row('heading_1')).toHaveClass('ml-7')
  })

  it('asks before removing a section, naming how many tiles go with it, and Keep it keeps it', async () => {
    await openEditor()
    fireEvent.click(within(row('orders')).getByRole('button', { name: REMOVE }))
    const ask = await screen.findByRole('alertdialog', { name: removeSectionTitle('Orders') })
    expect(ask).toHaveTextContent(sectionGoesWith(3))
    fireEvent.click(within(ask).getByRole('button', { name: KEEP_SECTION }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(parts()).toContain('orders')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('removes the section with everything in it once asked', async () => {
    await openEditor()
    fireEvent.click(within(row('orders')).getByRole('button', { name: REMOVE }))
    const ask = await screen.findByRole('alertdialog', { name: removeSectionTitle('Orders') })
    fireEvent.click(within(ask).getByRole('button', { name: REMOVE_SECTION }))
    await waitFor(() => expect(order()).toBe('title note week'))
    for (const id of ['orders', 'figures', 'orders_count', 'month', 'latest_list']) expect(parts()).not.toContain(id)
  })

  it('says the server’s sentence when it refuses the saved version', async () => {
    api.saveDashboardVersion.mockRejectedValue(refusal(422, NESTED_REFUSED))
    await openEditor()
    commit(within(openPart('week')).getByRole('textbox', { name: TITLE_FIELD }), 'Next week')
    const band = await screen.findByRole('region', { name: DRAFT })
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    fireEvent.click(within(await screen.findByTestId('save-version')).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByText(NESTED_REFUSED)).toBeInTheDocument()
  })
})

describe('a list’s items shown and a target', () => {
  it('changes how many items a list shows', async () => {
    await openEditor()
    const list = openPart('latest_list')
    const items = within(list).getByRole('combobox', { name: LIST_LIMIT_FIELD })
    expect(items).toHaveValue('5')
    fireEvent.change(items, { target: { value: '20' } })
    await waitFor(() => expect(screen.getByTestId('surface-changed')).toHaveTextContent('latest_list'))
  })

  it('says a target comes from a source, replaces it with a number typed, and refuses what is not a number', async () => {
    const editor = await openEditor()
    const month = openPart('month')
    expect(within(month).getByTestId('target-from-source')).toHaveTextContent(TARGET_FROM_SOURCE)
    commit(within(month).getByRole('textbox', { name: TARGET_FIELD }), '1,500 kg')
    expect(within(editor).getByTestId('editor-refused')).toHaveTextContent(TARGET_NOT_A_NUMBER)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    commit(within(row('month')).getByRole('textbox', { name: TARGET_FIELD }), '1500')
    await waitFor(() => expect(within(row('month')).getByRole('textbox', { name: TARGET_FIELD })).toHaveValue('1500'))
    expect(within(row('month')).queryByTestId('target-from-source')).toBeNull()
    expect(within(editor).queryByTestId('editor-refused')).toBeNull()
  })
})
