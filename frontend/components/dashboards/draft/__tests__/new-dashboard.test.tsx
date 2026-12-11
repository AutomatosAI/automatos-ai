/**
 * PRD-300 US-211, US-213 — describing a dashboard on the Dashboards page. A manager has the box with the connected
 * apps under it; a sentence is one turn with Auto (mocked at `describeDashboard`'s seam), which says what Auto is doing
 * over placeholder tiles and then draws the draft with the figures the browser read (the draft route, mocked). Stop
 * keeps nothing; a refused draft draws nothing and keeps the box; Auto's words go in one note; Save makes the
 * dashboard marked as made by Auto and says the outcome on the dashboard it opens; Discard stores nothing. What goes to
 * Auto holds the sentence and never a figure. `apiClient` and the workspace are mocked as the neighbouring tests do.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

import type { DescribeFn } from './draft-fixtures'

const api = vi.hoisted(() => ({
  listDashboards: vi.fn(),
  getDashboardStarters: vi.fn(),
  getDashboardSources: vi.fn(),
  draftDashboard: vi.fn(),
  makeDashboard: vi.fn(),
}))
const workspaceState = vi.hoisted(() => ({
  workspace: { id: 'ws-1', name: 'Acme', role: 'owner' as string, dashboards: true },
}))
const describeTurn = vi.hoisted(() => vi.fn<DescribeFn>())
const router = vi.hoisted(() => ({ push: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => workspaceState,
  useWorkspaceOptional: () => workspaceState,
}))
vi.mock('next/navigation', () => ({ useRouter: () => router, usePathname: () => '/dashboards' }))
vi.mock('@clerk/nextjs', () => ({ useReverification: (fetcher: unknown) => fetcher }))
vi.mock('@/lib/dashboards/describe', async (importOriginal) => ({
  ...(await importOriginal<typeof import('@/lib/dashboards/describe')>()),
  describeDashboard: describeTurn,
}))
vi.mock('@/components/dashboards/tiles/dashboard-surface', async () => {
  const { StandInSurface } = await import('./draft-fixtures')
  return { DashboardSurface: StandInSurface }
})

import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'
import { WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { describeText } from '@/lib/dashboards/describe'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import {
  BEING_DRAFTED,
  BUILD,
  DESCRIBE_EXAMPLE,
  DISCARD,
  DRAFT,
  DRAFT_BAND,
  NOTHING_CONNECTED_LINE,
  NO_DRAFT,
  NO_DRAFT_MADE,
  OPEN_TOOLS,
  SAVED_WAITING,
  SAVE_DASHBOARD,
  SEND,
  STOP,
  WHAT_SHOULD_CHANGE,
  WHAT_TO_SEE,
  YOU_SEE_FIGURES,
  connectedLine,
  savedEveryone,
} from '@/lib/dashboards/labels'

import { NewDashboard } from '../new-dashboard'
import { useSavedOutcomeStore } from '../saved-outcome'
import { DRAFT as AUTO_DRAFT, FIGURE, FIGURE_WORDS, SENTENCE, draftAnswerOf, holdTurn, refusal, savedChange, settled, type HeldTurn } from './draft-fixtures'

const DOING = 'Trying Shop · List orders'
const LEFT_OUT = 'I left out support tickets: the support app is not connected.'

function renderPage() {
  return renderWithQuery(<NewDashboard rest={<p data-testid="the-list">the list</p>} />)
}

function say(label: string, sentence: string) {
  const box = screen.getByLabelText(label)
  fireEvent.change(box, { target: { value: sentence } })
  fireEvent.keyDown(box, { key: 'Enter' })
}

/** Describes `SENTENCE`, plays a draft and the turn's end; the draft is drawn with its figures. */
async function drafted(turn: HeldTurn, words = '') {
  renderPage()
  say(WHAT_TO_SEE, SENTENCE)
  await turn.play((h) => {
    h.onChatId('chat-1')
    h.onDraft(AUTO_DRAFT)
    h.onWords(words)
  })
  await turn.end({ kind: 'drafted', draft: AUTO_DRAFT })
  await screen.findByText(`figure ${FIGURE}`)
}

beforeEach(() => {
  api.listDashboards.mockResolvedValue([])
  api.getDashboardStarters.mockResolvedValue([])
  api.getDashboardSources.mockResolvedValue({ apps: [{ app: 'SHOP', label: 'Shop', read_actions: 3 }, { app: 'MAIL', label: 'Mail', read_actions: 2 }] })
  api.draftDashboard.mockResolvedValue(draftAnswerOf())
})

afterEach(async () => {
  cleanup()
  // A test may end while a turn is open: the unmount stops it, and its ending runs before the store is cleared.
  await settled()
  for (const mock of Object.values(api)) mock.mockReset()
  describeTurn.mockReset()
  router.push.mockReset()
  useDraftStore.getState().clear()
  useSavedOutcomeStore.getState().clear()
})

describe('the description box', () => {
  it('asks what to see, with its example and Build, and names the connected apps and that Auto never sees the figures', async () => {
    renderPage()
    const box = screen.getByLabelText(WHAT_TO_SEE)
    expect(box).toHaveAttribute('placeholder', DESCRIBE_EXAMPLE)
    expect(screen.getByRole('button', { name: BUILD })).toBeDisabled()
    expect(await screen.findByTestId('connected-line')).toHaveTextContent(connectedLine(['Shop', 'Mail']))
    expect(screen.getByTestId('the-list')).toBeInTheDocument()
  })

  it('says what Auto can build from when nothing is connected', async () => {
    api.getDashboardSources.mockResolvedValue({ apps: [] })
    renderPage()
    expect(await screen.findByTestId('connected-line')).toHaveTextContent(NOTHING_CONNECTED_LINE)
  })
})

describe('building, and the draft', () => {
  it('sends the sentence as one turn, says what Auto is doing over placeholder tiles, then draws the draft with its figures', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    expect(turn.requests()).toEqual([{ sentence: SENTENCE, chatId: null }])
    expect(screen.getByLabelText(WHAT_TO_SEE)).toHaveValue(SENTENCE)
    expect(screen.getByRole('button', { name: STOP })).toBeInTheDocument()
    await turn.play((h) => h.onDoing(DOING))
    expect(screen.getByTestId('working-line')).toHaveTextContent(DOING)
    expect(screen.getByRole('status', { name: BEING_DRAFTED })).toBeInTheDocument()
    expect(screen.queryByText(/\d+ of \d+/)).toBeNull()
    expect(screen.queryByTestId('the-list')).toBeNull()

    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledWith(WORKED_DOCUMENT, undefined)
    const band = screen.getByRole('region', { name: DRAFT })
    expect(band).toHaveTextContent(DRAFT_BAND)
    expect(band).toHaveTextContent(YOU_SEE_FIGURES)
    expect(screen.getByRole('heading', { name: AUTO_DRAFT.title })).toBeInTheDocument()
    await turn.end({ kind: 'drafted', draft: AUTO_DRAFT })
    expect(screen.getByLabelText(WHAT_SHOULD_CHANGE)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: SEND })).toBeInTheDocument()
  })

  it('Stop ends the turn and returns the page to rest, keeping nothing, not even a draft that had arrived', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    fireEvent.click(await screen.findByRole('button', { name: STOP }))
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    expect(screen.getByLabelText(WHAT_TO_SEE)).toHaveValue('')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(screen.getByTestId('the-list')).toBeInTheDocument()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('says the server’s sentence for a draft it refuses: nothing is drawn, nothing can be saved, and the box stays', async () => {
    api.draftDashboard.mockRejectedValue(refusal(422, 'A tile names a source this workspace cannot read.'))
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    expect(await screen.findByRole('alert')).toHaveTextContent('A tile names a source this workspace cannot read.')
    expect(screen.queryByTestId('surface')).toBeNull()
    expect(screen.queryByRole('button', { name: SAVE_DASHBOARD })).toBeNull()
    expect(screen.getByRole('button', { name: DISCARD })).toBeInTheDocument()
    expect(screen.getByLabelText(WHAT_SHOULD_CHANGE)).toBeInTheDocument()
  })

  it('continues the same chat from the slim box, and the draft that comes back replaces this one', async () => {
    const turn = holdTurn(describeTurn)
    await drafted(turn)
    say(WHAT_SHOULD_CHANGE, 'Add the refunds')
    expect(turn.requests()[1]).toEqual({ sentence: 'Add the refunds', chatId: 'chat-1' })
    await turn.play((h) => h.onDraft({ ...AUTO_DRAFT, title: 'Orders and refunds', document: { ...WORKED_DOCUMENT } }))
    expect(await screen.findByRole('heading', { name: 'Orders and refunds' })).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledTimes(2)
  })
})

describe('what goes to Auto', () => {
  it('is the sentence alone, never a figure the screen read, even while a draft with its figures is drawn', async () => {
    const turn = holdTurn(describeTurn)
    await drafted(turn)
    say(WHAT_SHOULD_CHANGE, 'Show it by week')
    for (const request of turn.requests()) {
      const sent = `${describeText(request)} ${JSON.stringify(request)}`
      for (const figure of FIGURE_WORDS) expect(sent).not.toContain(figure)
    }
    expect(describeText(turn.requests()[0])).toContain(SENTENCE)
    expect(describeText(turn.requests()[1])).toContain('Show it by week')
  })
})

describe('what Auto said', () => {
  it('holds Auto’s closing words in one note, whose one action is Open Tools', async () => {
    await drafted(holdTurn(describeTurn), LEFT_OUT)
    const note = screen.getByTestId('auto-note')
    expect(note).toHaveTextContent(LEFT_OUT)
    expect(within(note).getByRole('link', { name: OPEN_TOOLS })).toHaveAttribute('href', '/tools')
    expect(screen.getByRole('region', { name: DRAFT })).toBeInTheDocument()
  })

  it('with no draft: the note, its action, and the line that no draft was made, and the box at rest', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, 'How many people visited this month?')
    await turn.play((h) => h.onWords('Nothing connected can show that.'))
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    const note = await screen.findByTestId('auto-note')
    expect(note).toHaveTextContent('Nothing connected can show that.')
    expect(note).toHaveTextContent(NO_DRAFT_MADE)
    expect(within(note).getByRole('link', { name: OPEN_TOOLS })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(screen.getByRole('button', { name: BUILD })).toBeInTheDocument()
  })
})

describe('saving, and discarding', () => {
  it('saves it marked as made by Auto, opens it, and leaves the outcome: who can see it now', async () => {
    api.makeDashboard.mockResolvedValue(savedChange('workspace', false))
    await drafted(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: SAVE_DASHBOARD }))
    await waitFor(() => expect(router.push).toHaveBeenCalledWith('/dashboards/d-new'))
    expect(api.makeDashboard).toHaveBeenCalledWith({
      title: AUTO_DRAFT.title,
      document: WORKED_DOCUMENT,
      described_as: SENTENCE,
      made_by_auto: true,
    })
    expect(useSavedOutcomeStore.getState().outcome).toEqual({ workspaceId: 'ws-1', dashboardId: 'd-new', sentence: savedEveryone('Acme') })
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('says it waits for another manager where the answer says a version waits', async () => {
    api.makeDashboard.mockResolvedValue(savedChange('managers', true))
    await drafted(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: SAVE_DASHBOARD }))
    await waitFor(() => expect(router.push).toHaveBeenCalled())
    expect(useSavedOutcomeStore.getState().outcome?.sentence).toBe(SAVED_WAITING)
  })

  it('shows a refusal’s sentence and keeps the draft', async () => {
    api.makeDashboard.mockRejectedValue(refusal(422, 'A dashboard has a title of 1 to 120 characters.'))
    await drafted(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: SAVE_DASHBOARD }))
    expect(await screen.findByRole('alert')).toHaveTextContent('A dashboard has a title of 1 to 120 characters.')
    expect(screen.getByRole('region', { name: DRAFT })).toBeInTheDocument()
    expect(router.push).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held?.draft.title).toBe(AUTO_DRAFT.title)
  })

  it('Discard while a change is being drafted stops that turn, and nothing brings the discarded draft back', async () => {
    const turn = holdTurn(describeTurn)
    await drafted(turn)
    say(WHAT_SHOULD_CHANGE, 'Add the refunds')
    expect(turn.requests()).toHaveLength(2)
    fireEvent.click(screen.getByRole('button', { name: DISCARD }))
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    await settled()
    expect(screen.queryByRole('button', { name: STOP })).toBeNull()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('Discard drops the draft and stores nothing', async () => {
    await drafted(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: DISCARD }))
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(api.makeDashboard).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held).toBeNull()
  })
})
