/**
 * PRD-300 US-214 — changing an open dashboard by saying, for a manager. A sentence goes to Auto naming the dashboard
 * by its title and id (and, from the panel a tile's "Change" opens, the tile by its label), never a figure; the change
 * that comes back is read with the dashboard's id and drawn in place of the shown version, the parts that differ
 * marked; saving it saves a version (shown at once, or waiting); Discard saves nothing; Remove in the panel is an
 * unsaved change by Data's edit; with no draft, Auto's words and "Nothing was added". The turn is mocked at
 * `describeDashboard`'s seam, and `apiClient` and the workspace as the neighbouring tests do.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

import type { DescribeFn } from './draft-fixtures'

const api = vi.hoisted(() => ({ draftDashboard: vi.fn(), saveDashboardVersion: vi.fn() }))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'admin' as string, dashboards: true },
}))
const describeTurn = vi.hoisted(() => vi.fn<DescribeFn>())

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => '/dashboards/one' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/hooks/use-mobile', () => ({ useIsTabletOrBelow: () => false, useIsMobile: () => false }))
vi.mock('@/lib/dashboards/describe', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/dashboards/describe')>()),
  describeDashboard: describeTurn,
}))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('./draft-fixtures')
  return { DashboardSurface: StandInSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { DASHBOARD_ID, RECORD, WORKED_DOCUMENT, readAnswer } from '@/lib/dashboards/__tests__/fixtures'
import { describeText } from '@/lib/dashboards/describe'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { setLabel } from '@/lib/dashboards/edit'
import {
  CHANGE,
  CHANGE_A_TILE,
  DISCARD,
  DRAFT,
  NEEDS_APPROVAL_NOTICE,
  NOTE_LABEL,
  NOTHING_ADDED,
  NO_DRAFT,
  SAVE_VERSION,
  SHOWN_NOW_OUTCOME,
  STOP,
  TILE_CHANGE_NOTE,
  WAITING_BY_YOU,
  WHAT_SHOULD_CHANGE,
  tileMenu,
} from '@/lib/dashboards/labels'
import { parseDashboardAnswer } from '@/lib/dashboards/parse'
import type { DashboardAnswer, DashboardDraft, PageMessage } from '@/lib/dashboards/types'

import { ChangeBySaying } from '../change-by-saying'
import { useSavedOutcomeStore } from '../saved-outcome'
import {
  FIGURE,
  FIGURE_WORDS,
  StandInSurface,
  TABLE_ID,
  TABLE_LABEL,
  TILE_ID,
  TILE_LABEL,
  draftAnswerOf,
  holdTurn,
  savedChange,
  settled,
  type HeldTurn,
} from './draft-fixtures'

/** The change's figures, read from the draft route: not the shown version's. */
const CHANGE_FIGURE = 5150
const NOT_CHANGED: ReadonlySet<string> = new Set<string>()
const TILE: TileContextValue = { canManage: true, refreshing: false, changedIds: NOT_CHANGED, selectedId: null }
const BY_WEEK = setLabel(WORKED_DOCUMENT, TILE_ID, 'Orders by week').message
const CHANGED: DashboardDraft = { title: RECORD.title, described_as: RECORD.described_as, document: BY_WEEK, dashboard_id: DASHBOARD_ID }

function answerOf(overrides: Record<string, unknown> = {}): DashboardAnswer {
  const answer = parseDashboardAnswer({ ...readAnswer(FIGURE), ...overrides })
  if (answer === null) throw new Error('the fixture is not of its shape')
  return answer
}

function renderChanges(answer: DashboardAnswer = answerOf()) {
  return renderWithQuery(
    <ChangeBySaying answer={answer} data={undefined} tile={TILE} renderShown={(tile) => <StandInSurface messages={answer.messages} tile={tile} />} />,
  )
}

function say(label: string, sentence: string) {
  const box = screen.getByLabelText(label)
  fireEvent.change(box, { target: { value: sentence } })
  fireEvent.keyDown(box, { key: 'Enter' })
}

async function openPanel(label: string) {
  fireEvent.keyDown(screen.getByRole('button', { name: tileMenu(label) }), { key: 'Enter' })
  const menu = await screen.findByRole('menu')
  fireEvent.click(within(menu).getByRole('menuitem', { name: CHANGE }))
  return screen.findByRole('complementary', { name: CHANGE_A_TILE })
}

/** Sends a change and plays the draft Auto hands back; the change is drawn with its figures. */
async function changed(turn: HeldTurn, answer?: DashboardAnswer) {
  renderChanges(answer)
  say(WHAT_SHOULD_CHANGE, 'Count the orders by week')
  await turn.play((h) => {
    h.onChatId('chat-9')
    h.onDraft(CHANGED)
  })
  await turn.end({ kind: 'drafted', draft: CHANGED })
  await screen.findByRole('region', { name: DRAFT })
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document, CHANGE_FIGURE))
})

afterEach(async () => {
  cleanup()
  // A test may end while a turn is open: the unmount stops it, and its ending runs before the store is cleared.
  await settled()
  vi.unstubAllGlobals()
  for (const mock of Object.values(api)) mock.mockReset()
  describeTurn.mockReset()
  useDraftStore.getState().clear()
  useSavedOutcomeStore.getState().clear()
})

describe('a sentence about the dashboard', () => {
  it('goes to Auto with the dashboard’s title and id and no figure, and the page says what Auto is doing', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(WHAT_SHOULD_CHANGE, 'Add the refunds')
    const request = turn.requests()[0]
    expect(request).toEqual({ sentence: 'Add the refunds', chatId: null, dashboard: { id: DASHBOARD_ID, title: RECORD.title, tileLabel: null } })
    const sent = `${describeText(request)} ${JSON.stringify(request)}`
    expect(sent).toContain(RECORD.title)
    expect(sent).toContain(DASHBOARD_ID)
    for (const figure of [...FIGURE_WORDS, String(CHANGE_FIGURE)]) expect(sent).not.toContain(figure)
    await turn.play((h) => h.onDoing('Trying Shop · List refunds'))
    expect(screen.getByTestId('working-line')).toHaveTextContent('Trying Shop · List refunds')
  })

  it('says Auto’s words and that nothing was added when no draft comes back', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(WHAT_SHOULD_CHANGE, 'Add payouts by week')
    await turn.play((h) => h.onWords('I could not get payouts by week: the payments app refused the request.'))
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    const note = await screen.findByTestId('auto-note')
    expect(note).toHaveTextContent('I could not get payouts by week: the payments app refused the request.')
    expect(note).toHaveTextContent(NOTHING_ADDED)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })
})

describe('the change that comes back', () => {
  it('is read with the dashboard’s id and drawn in place of the shown version, the part that differs marked', async () => {
    await changed(holdTurn(describeTurn))
    expect(api.draftDashboard).toHaveBeenCalledWith(BY_WEEK, DASHBOARD_ID)
    expect(await screen.findByText(`figure ${CHANGE_FIGURE}`)).toBeInTheDocument()
    expect(screen.getByTestId('surface-changed')).toHaveTextContent(TILE_ID)
    expect(screen.getByTestId('surface-changed')).not.toHaveTextContent(TABLE_ID)
  })

  it('is saved as a version with its note, and the page says it is shown at once', async () => {
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', false, DASHBOARD_ID))
    await changed(holdTurn(describeTurn))
    await screen.findByText(`figure ${CHANGE_FIGURE}`)
    fireEvent.click(within(screen.getByRole('region', { name: DRAFT })).getByRole('button', { name: SAVE_VERSION }))
    const row = await screen.findByTestId('save-version')
    fireEvent.change(within(row).getByLabelText(NOTE_LABEL), { target: { value: 'By week, not by day' } })
    fireEvent.click(within(row).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(SHOWN_NOW_OUTCOME)
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, BY_WEEK, 'By week, not by day')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('says, where approval is on, that it must be approved, and after saving that it waits', async () => {
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', true, DASHBOARD_ID))
    await changed(holdTurn(describeTurn), answerOf({ needs_approval: true }))
    await screen.findByText(`figure ${CHANGE_FIGURE}`)
    fireEvent.click(within(screen.getByRole('region', { name: DRAFT })).getByRole('button', { name: SAVE_VERSION }))
    const row = await screen.findByTestId('save-version')
    expect(row).toHaveTextContent(NEEDS_APPROVAL_NOTICE)
    fireEvent.click(within(row).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(WAITING_BY_YOU)
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, BY_WEEK, undefined)
  })

  it('Discard while another change is being drafted stops that turn, and nothing brings the change back', async () => {
    const turn = holdTurn(describeTurn)
    await changed(turn)
    say(WHAT_SHOULD_CHANGE, 'Add the refunds')
    expect(turn.requests()).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: DISCARD }))
    await waitFor(() => expect(screen.queryByRole('button', { name: STOP })).toBeNull())
    await settled()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('Discard returns to the shown version and saves nothing', async () => {
    await changed(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: DISCARD }))
    await waitFor(() => expect(screen.queryByRole('region', { name: DRAFT })).toBeNull())
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(screen.getByTestId('surface-changed')).toBeEmptyDOMElement()
    expect(api.saveDashboardVersion).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held).toBeNull()
  })
})

describe('the panel for one tile', () => {
  it('opens from the tile’s Change with its name and the note, selects the tile, and a quick choice names the tile to Auto', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    const panel = await openPanel(TILE_LABEL)
    expect(within(panel).getByRole('heading', { name: TILE_LABEL })).toBeInTheDocument()
    expect(panel).toHaveTextContent(TILE_CHANGE_NOTE)
    expect(screen.getByTestId('surface-selected')).toHaveTextContent(TILE_ID)
    fireEvent.click(within(panel).getByRole('button', { name: 'Weekly' }))
    const request = turn.requests()[0]
    expect(request.dashboard).toEqual({ id: DASHBOARD_ID, title: RECORD.title, tileLabel: TILE_LABEL })
    const sent = `${describeText(request)} ${JSON.stringify(request)}`
    expect(describeText(request)).toContain(TILE_LABEL)
    for (const figure of FIGURE_WORDS) expect(sent).not.toContain(figure)
    await turn.play((h) => h.onWords('I will count the same orders by week. The tile keeps its place.'))
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    expect(await within(panel).findByTestId('panel-answer')).toHaveTextContent('I will count the same orders by week.')
  })

  it('Remove takes the tile out by the page’s own edit, as an unsaved change like any other', async () => {
    renderChanges()
    const panel = await openPanel(TABLE_LABEL)
    fireEvent.click(within(panel).getByRole('button', { name: /Remove/ }))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    await waitFor(() => expect(api.draftDashboard).toHaveBeenCalled())
    const [document, dashboardId] = api.draftDashboard.mock.calls[0]
    expect(dashboardId).toBe(DASHBOARD_ID)
    expect(document.createSurface.components.map((part: { id: string }) => part.id)).not.toContain(TABLE_ID)
    expect(describeTurn).not.toHaveBeenCalled()
  })

  it('says why a tile in a row of two cannot be removed, and changes nothing', async () => {
    renderChanges()
    const panel = await openPanel(TILE_LABEL)
    fireEvent.click(within(panel).getByRole('button', { name: /Remove/ }))
    expect(await screen.findByRole('alert')).toHaveTextContent('A row holds two to four tiles')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })
})

describe('a dashboard saved from a draft', () => {
  it('says the outcome the Dashboards page left for it, once', async () => {
    useSavedOutcomeStore.getState().say({ workspaceId: 'ws-1', dashboardId: DASHBOARD_ID, sentence: 'Saved. Everyone in Acme can see it now.' })
    renderChanges()
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent('Saved. Everyone in Acme can see it now.')
    await waitFor(() => expect(useSavedOutcomeStore.getState().outcome).toBeNull())
  })
})
