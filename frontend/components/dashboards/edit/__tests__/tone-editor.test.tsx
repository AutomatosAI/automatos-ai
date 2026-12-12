/**
 * PRD-300 US-230 (D22, decided by the owner, 11 Dec 2026) — a list's "Status colours" in the editor, on the dashboard
 * with two sections: a list with none says so; a word is added with its colour, its word and its colour changed and
 * removed, each change marking the list as changed; a word that shows nothing, a word already listed and a
 * thirteenth word are refused with their sentences and nothing changes: a word typed to add stays in its field, and
 * a row whose new word was refused shows again the word the list holds. `apiClient` and the workspace are mocked as
 * the editor's other tests do; the dashboard is drawn by the real surface, and the list's colours are in its "More",
 * which stays open while the dashboard is drawn again after each change.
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
import { draftAnswerOf } from '@/components/dashboards/draft/__tests__/draft-fixtures'
import { dataOf, readOf } from '@/components/dashboards/open/__tests__/open-fixtures'
import { DASHBOARD_ID, TASKS_STATE, orderState } from '@/lib/dashboards/__tests__/fixtures'
import { GROUPED_COMPONENTS, GROUPED_DOCUMENT, groupedWith } from '@/lib/dashboards/__tests__/section-fixtures'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import {
  ADD_TONE,
  CHANGED_NOT_SAVED,
  NEW_STATUS_TONE,
  NEW_STATUS_WORD,
  NO_TONES,
  STATUS_WORD_LENGTH,
  TONES_FIELD,
  TONES_FULL,
  removeTone,
  statusToneField,
  statusWordField,
  statusWordListed,
} from '@/lib/dashboards/labels'
import { EDIT } from '@/lib/dashboards/labels-at-rest'
import type { PageMessage } from '@/lib/dashboards/types'

import { OpenDashboard } from '../../open/open-dashboard'
import { more, openMore } from './in-place-fixtures'

const FETCHED_AT = '2026-12-10T21:02:00Z'
const LIST = 'latest_list'
const LIST_LABEL = 'Latest orders'

/** A dashboard as the read answers it: its document, and its message with the figures. */
function answered(document: PageMessage) {
  const message: PageMessage = {
    ...document,
    createSurface: { ...document.createSurface, dataModel: { feeds: { orders: orderState(42), tasks: TASKS_STATE } } },
  }
  return readOf({ document, messages: [message] })
}

/** The grouped dashboard whose list colours `count` words. */
function withWords(count: number): PageMessage {
  const tones = Array.from({ length: count }, (_, index) => ({ status: `Word ${index + 1}`, tone: 'good' }))
  return groupedWith(GROUPED_COMPONENTS.map((component) => (component.id === LIST ? { ...component, tones } : component)))
}

/** Opens the editor and the list's "More"; `refused()` is the sentence of a refused change said there. */
async function openList(): Promise<{ refused: () => HTMLElement; tones: HTMLElement }> {
  renderWithQuery(<OpenDashboard id={DASHBOARD_ID} />)
  fireEvent.click(await screen.findByRole('button', { name: EDIT }))
  await screen.findByTestId(`frame-${LIST}`)
  const fields = await openMore(LIST_LABEL)
  return { refused: () => within(more()).getByTestId('more-refused'), tones: within(fields).getByTestId('tone-fields') }
}

const tonesNow = () => within(more()).getByTestId('tone-fields')

async function expectListChanged() {
  await waitFor(() => expect(within(screen.getByRole('region', { name: LIST_LABEL })).getByText(CHANGED_NOT_SAVED)).toBeInTheDocument())
}

function addWord(word: string, tone: string) {
  const add = within(tonesNow()).getByTestId('tone-add')
  fireEvent.change(within(add).getByRole('textbox', { name: NEW_STATUS_WORD }), { target: { value: word } })
  fireEvent.change(within(add).getByRole('combobox', { name: NEW_STATUS_TONE }), { target: { value: tone } })
  fireEvent.click(within(add).getByRole('button', { name: ADD_TONE }))
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  api.getDashboard.mockResolvedValue(answered(GROUPED_DOCUMENT))
  api.getDashboardData.mockResolvedValue(dataOf(FETCHED_AT))
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document))
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  for (const mock of Object.values(api)) mock.mockReset()
  useDraftStore.getState().clear()
})

describe('a list’s status colours in the editor', () => {
  it('says a list with none colours no status, under its own group', async () => {
    const { tones } = await openList()
    expect(within(tones).getByText(TONES_FIELD)).toBeInTheDocument()
    expect(within(tones).getByText(NO_TONES)).toBeInTheDocument()
  })

  it('adds a word with its colour, then changes its colour and its word', async () => {
    await openList()
    addWord('Overdue', 'bad')
    await waitFor(() => expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })).toHaveValue('Overdue'))
    expect(within(tonesNow()).getByRole('combobox', { name: statusToneField(1) })).toHaveValue('bad')
    expect(within(tonesNow()).queryByText(NO_TONES)).toBeNull()
    await expectListChanged()

    fireEvent.change(within(tonesNow()).getByRole('combobox', { name: statusToneField(1) }), { target: { value: 'warn' } })
    await waitFor(() => expect(within(tonesNow()).getByRole('combobox', { name: statusToneField(1) })).toHaveValue('warn'))

    const word = within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })
    fireEvent.change(word, { target: { value: 'Late' } })
    fireEvent.blur(word)
    await waitFor(() => expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })).toHaveValue('Late'))
    expect(within(tonesNow()).getByRole('button', { name: removeTone('Late') })).toBeInTheDocument()
  })

  it('removes a word, and says again that no status has a colour', async () => {
    api.getDashboard.mockResolvedValue(answered(withWords(1)))
    await openList()
    fireEvent.click(within(tonesNow()).getByRole('button', { name: removeTone('Word 1') }))
    await waitFor(() => expect(within(tonesNow()).getByText(NO_TONES)).toBeInTheDocument())
    expect(within(tonesNow()).queryByRole('textbox', { name: statusWordField(1) })).toBeNull()
    await expectListChanged()
  })

  it('refuses a word that shows nothing, and a word already listed in another case', async () => {
    const { refused } = await openList()
    addWord('   ', 'good')
    expect(refused()).toHaveTextContent(STATUS_WORD_LENGTH)
    expect(within(tonesNow()).getByText(NO_TONES)).toBeInTheDocument()

    addWord('Paid', 'good')
    await waitFor(() => expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })).toHaveValue('Paid'))
    addWord('PAID', 'bad')
    expect(refused()).toHaveTextContent(statusWordListed('PAID'))
    expect(within(tonesNow()).queryByRole('textbox', { name: statusWordField(2) })).toBeNull()
  })

  it('keeps a refused word in the field that adds, and empties the field once a word is added', async () => {
    const { refused } = await openList()
    addWord('Paid', 'good')
    await waitFor(() => expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })).toHaveValue('Paid'))
    expect(within(tonesNow()).getByRole('textbox', { name: NEW_STATUS_WORD })).toHaveValue('')

    addWord('PAID', 'bad')
    expect(refused()).toHaveTextContent(statusWordListed('PAID'))
    expect(within(tonesNow()).getByRole('textbox', { name: NEW_STATUS_WORD })).toHaveValue('PAID')
    expect(within(tonesNow()).getByRole('combobox', { name: NEW_STATUS_TONE })).toHaveValue('bad')
  })

  it('shows a row’s saved word again when its new word is refused', async () => {
    const { refused } = await openList()
    addWord('Paid', 'good')
    await waitFor(() => expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })).toHaveValue('Paid'))
    addWord('Late', 'bad')
    await waitFor(() => expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(2) })).toHaveValue('Late'))

    const second = within(tonesNow()).getByRole('textbox', { name: statusWordField(2) })
    fireEvent.change(second, { target: { value: 'PAID' } })
    fireEvent.blur(second)

    expect(refused()).toHaveTextContent(statusWordListed('PAID'))
    expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(2) })).toHaveValue('Late')
    expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(1) })).toHaveValue('Paid')
  })

  it('refuses a thirteenth word', async () => {
    api.getDashboard.mockResolvedValue(answered(withWords(12)))
    const { refused } = await openList()
    expect(within(tonesNow()).getByRole('textbox', { name: statusWordField(12) })).toHaveValue('Word 12')
    addWord('One more', 'bad')
    expect(refused()).toHaveTextContent(TONES_FULL)
    expect(within(tonesNow()).queryByRole('textbox', { name: statusWordField(13) })).toBeNull()
  })
})
