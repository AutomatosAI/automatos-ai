/**
 * PRD-300 US-211, US-213, the "Tell Auto" bar (11 Dec) and the page at rest (12 Dec) — describing a new dashboard on
 * its own page (the side menu's "New dashboard"). A manager has the box with the connected apps under it, and no Tell
 * Auto bar until a sentence is sent; a sentence is one turn with Auto (mocked at `describeDashboard`'s
 * seam), and the dashboard being described takes the page: "Untitled dashboard", placeholder tiles while Auto drafts,
 * then the draft with the figures the browser read (the draft route, mocked), and the bar pinned to its bottom with
 * Auto's answer. The first draft is open until Keep (the band then docks above the bar) or Undo (back to rest, the
 * sentence in the box). Stop applies nothing; a refused draft draws nothing; a turn with no draft says so on the card;
 * Save makes the dashboard marked as made by Auto and says the outcome on the dashboard it opens; Discard asks first
 * and stores nothing. What goes to Auto holds the sentence and never a figure. `apiClient` and the workspace are
 * mocked as the neighbouring tests do.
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
import { DASHBOARD_ID, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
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
  STOP,
  WHAT_TO_SEE,
  YOU_SEE_FIGURES,
  connectedLine,
  savedEveryone,
} from '@/lib/dashboards/labels'
import { KEEP_THE_DRAFT, REPLACE_HELD_TITLE, REPLACE_IT } from '@/lib/dashboards/labels-chat-card'
import {
  AS_IT_WAS,
  AUTO_ANSWER,
  DESCRIBE_THIS,
  DISMISS,
  IDEAS_FROM_APPS,
  IDEAS_FROM_DASHBOARD,
  KEEP,
  NO_TILES_YET,
  STOPPED_NOTHING_CHANGED,
  TELL_AUTO,
  TELL_AUTO_NEXT,
  UNDO,
  UNTITLED_DASHBOARD,
  newIdeaFromApp,
} from '@/lib/dashboards/labels-tell-auto'

import { NewDashboard } from '../new-dashboard'
import { useSavedOutcomeStore } from '../saved-outcome'
import { DRAFT as AUTO_DRAFT, FIGURE, FIGURE_WORDS, SENTENCE, draftAnswerOf, holdTurn, refusal, savedChange, settled, type HeldTurn } from './draft-fixtures'

const DOING = 'Trying Shop · List orders'
const LEFT_OUT = 'I left out support tickets: the support app is not connected.'

function renderPage() {
  return renderWithQuery(<NewDashboard start="describe" />)
}

function say(label: string, sentence: string) {
  const box = screen.getByLabelText(label)
  fireEvent.change(box, { target: { value: sentence } })
  fireEvent.keyDown(box, { key: 'Enter' })
}

function card(): HTMLElement {
  return screen.getByRole('region', { name: AUTO_ANSWER })
}

/** Describes `SENTENCE`, plays a draft and the turn's end; the draft is drawn with its figures, open. */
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
  await screen.findByRole('button', { name: KEEP })
}

/** As `drafted`, then Keep: the band docks above the bar. */
async function kept(turn: HeldTurn, words = '') {
  await drafted(turn, words)
  fireEvent.click(screen.getByRole('button', { name: KEEP }))
  return screen.findByRole('region', { name: DRAFT })
}

async function discardConfirmed() {
  fireEvent.click(within(screen.getByRole('region', { name: DRAFT })).getByRole('button', { name: DISCARD }))
  const ask = await screen.findByRole('alertdialog')
  fireEvent.click(within(ask).getByRole('button', { name: DISCARD }))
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
    expect(screen.getByTestId('new-dashboard')).toBeInTheDocument()
    expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
    expect(screen.queryByTestId('starting-point')).toBeNull()
  })

  it('says what Auto can build from when nothing is connected', async () => {
    api.getDashboardSources.mockResolvedValue({ apps: [] })
    renderPage()
    expect(await screen.findByTestId('connected-line')).toHaveTextContent(NOTHING_CONNECTED_LINE)
  })
})

describe('the dashboard being described', () => {
  it('takes the page once a sentence is sent: untitled, placeholder tiles, the sentence on the card and what Auto is doing', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    expect(turn.requests()).toEqual([{ sentence: SENTENCE, chatId: null }])
    expect(screen.getByRole('heading', { name: UNTITLED_DASHBOARD })).toBeInTheDocument()
    expect(screen.getByText(NO_TILES_YET)).toBeInTheDocument()
    expect(screen.getByRole('status', { name: BEING_DRAFTED })).toBeInTheDocument()
    expect(screen.queryByTestId('new-dashboard')).toBeNull()
    expect(screen.queryByLabelText(WHAT_TO_SEE)).toBeNull()
    expect(screen.getByTestId('card-sentence')).toHaveTextContent(SENTENCE)
    expect(screen.getByLabelText(TELL_AUTO)).toHaveValue('')
    expect(screen.getByRole('button', { name: STOP })).toBeInTheDocument()
    await turn.play((h) => h.onDoing(DOING))
    expect(screen.getByTestId('working-line')).toHaveTextContent(DOING)
  })

  it('draws the draft with its figures as it arrives, shimmering while Auto works, then open until Keep', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledWith(WORKED_DOCUMENT, undefined)
    expect(screen.getByRole('heading', { name: AUTO_DRAFT.title })).toBeInTheDocument()
    expect(screen.getByTestId('working-surface')).toHaveAttribute('data-changing', 'true')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()

    await turn.end({ kind: 'drafted', draft: AUTO_DRAFT })
    expect(card()).toHaveAttribute('data-fate', 'open')
    expect(screen.getByTestId('working-surface')).toHaveAttribute('data-changing', 'false')
    expect(screen.getByRole('button', { name: UNDO })).toBeInTheDocument()
    expect(screen.getByLabelText(TELL_AUTO)).toHaveAttribute('placeholder', TELL_AUTO_NEXT)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
  })

  it('Keep docks the band above the bar, closes the card and leaves the focus in the empty field', async () => {
    const band = await kept(holdTurn(describeTurn))
    expect(band).toHaveTextContent(DRAFT_BAND)
    expect(band).toHaveTextContent(YOU_SEE_FIGURES)
    expect(within(band).getByRole('button', { name: SAVE_DASHBOARD })).toBeEnabled()
    expect(screen.queryByRole('region', { name: AUTO_ANSWER })).toBeNull()
    await waitFor(() => expect(screen.getByLabelText(TELL_AUTO)).toHaveFocus())
    expect(screen.getByLabelText(TELL_AUTO)).toHaveValue('')
  })

  it('offers ideas from the connected apps beside a turn with no draft, and ideas from the draft once kept; one chosen fills the field without sending', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    expect(screen.queryByRole('group', { name: IDEAS_FROM_APPS })).toBeNull()
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    expect(screen.getByTestId('describe-this')).toHaveTextContent(DESCRIBE_THIS)
    const ideas = await screen.findByRole('group', { name: IDEAS_FROM_APPS })
    expect(within(ideas).getByRole('button', { name: DESCRIBE_EXAMPLE })).toBeInTheDocument()
    fireEvent.click(await within(ideas).findByRole('button', { name: newIdeaFromApp('Mail') }))
    expect(screen.getByLabelText(TELL_AUTO)).toHaveValue(newIdeaFromApp('Mail'))
    expect(turn.requests()).toHaveLength(1)

    say(TELL_AUTO, SENTENCE)
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    await turn.end({ kind: 'drafted', draft: AUTO_DRAFT })
    fireEvent.click(await screen.findByRole('button', { name: KEEP }))
    expect(await screen.findByRole('group', { name: IDEAS_FROM_DASHBOARD })).toBeInTheDocument()
  })

  it('Undo of the first draft returns to rest with the sentence in the box, selected, and nothing held', async () => {
    await drafted(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: UNDO }))
    const box = await screen.findByLabelText(WHAT_TO_SEE)
    expect(box).toHaveValue(SENTENCE)
    await waitFor(() => expect(box).toHaveFocus())
    expect(useDraftStore.getState().held).toBeNull()
    expect(screen.getByTestId('new-dashboard')).toBeInTheDocument()
    expect(screen.queryByLabelText(TELL_AUTO)).toBeNull()
  })

  it('Stop applies nothing, not even a draft that had arrived: the card says so and the sentence is back in the field', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    fireEvent.click(await screen.findByRole('button', { name: STOP }))
    await waitFor(() => expect(card()).toHaveAttribute('data-fate', 'stopped'))
    expect(card()).toHaveTextContent(STOPPED_NOTHING_CHANGED)
    expect(screen.getByLabelText(TELL_AUTO)).toHaveValue(SENTENCE)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
    fireEvent.click(within(card()).getByRole('button', { name: DISMISS }))
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    expect(screen.getByLabelText(WHAT_TO_SEE)).toHaveValue(SENTENCE)
  })

  it('says the server’s sentence for a draft it refuses: nothing is drawn and nothing can be saved', async () => {
    api.draftDashboard.mockRejectedValue(refusal(422, 'A tile names a source this workspace cannot read.'))
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    expect(await screen.findByRole('alert')).toHaveTextContent('A tile names a source this workspace cannot read.')
    expect(screen.queryByTestId('surface')).toBeNull()
    await turn.end({ kind: 'drafted', draft: AUTO_DRAFT })
    fireEvent.click(screen.getByRole('button', { name: KEEP }))
    const band = await screen.findByRole('region', { name: DRAFT })
    expect(within(band).queryByRole('button', { name: SAVE_DASHBOARD })).toBeNull()
    expect(within(band).getByRole('button', { name: DISCARD })).toBeInTheDocument()
  })

  it('continues the same chat from the bar, and the draft that comes back replaces this one', async () => {
    const turn = holdTurn(describeTurn)
    await kept(turn)
    say(TELL_AUTO, 'Add the refunds')
    expect(turn.requests()[1]).toEqual({ sentence: 'Add the refunds', chatId: 'chat-1' })
    await turn.play((h) => h.onDraft({ ...AUTO_DRAFT, title: 'Orders and refunds', document: { ...WORKED_DOCUMENT } }))
    expect(await screen.findByRole('heading', { name: 'Orders and refunds' })).toBeInTheDocument()
    expect(api.draftDashboard).toHaveBeenCalledTimes(2)
    expect(screen.getByRole('region', { name: DRAFT })).toBeInTheDocument()
  })
})

describe('describing one while a change to a dashboard waits unsaved', () => {
  const WAITING = {
    workspaceId: 'ws-1',
    draft: { ...AUTO_DRAFT, title: 'Support queue', dashboard_id: DASHBOARD_ID },
    chatId: null,
    baseVersion: 'v-2',
  }

  async function asked() {
    const turn = holdTurn(describeTurn)
    useDraftStore.getState().hold(WAITING)
    renderPage()
    say(WHAT_TO_SEE, SENTENCE)
    return { turn, question: await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE }) }
  }

  it('asks first; Keep the draft sends nothing, and leaves the change and the sentence as they are', async () => {
    const { turn, question } = await asked()
    fireEvent.click(within(question).getByRole('button', { name: KEEP_THE_DRAFT }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(turn.requests()).toHaveLength(0)
    expect(useDraftStore.getState().held).toEqual(WAITING)
    expect(screen.getByLabelText(WHAT_TO_SEE)).toHaveValue(SENTENCE)
  })

  it('goes on once the person says Replace it', async () => {
    const { turn, question } = await asked()
    fireEvent.click(within(question).getByRole('button', { name: REPLACE_IT }))
    await waitFor(() => expect(turn.requests()).toEqual([{ sentence: SENTENCE, chatId: null }]))
    await turn.play((h) => h.onDraft(AUTO_DRAFT))
    expect(useDraftStore.getState().held?.draft).toEqual(AUTO_DRAFT)
  })
})

describe('what goes to Auto', () => {
  it('is the sentence alone, never a figure the screen read, even while a draft with its figures is drawn', async () => {
    const turn = holdTurn(describeTurn)
    await kept(turn)
    say(TELL_AUTO, 'Show it by week')
    for (const request of turn.requests()) {
      const sent = `${describeText(request)} ${JSON.stringify(request)}`
      for (const figure of FIGURE_WORDS) expect(sent).not.toContain(figure)
    }
    expect(describeText(turn.requests()[0])).toContain(SENTENCE)
    expect(describeText(turn.requests()[1])).toContain('Show it by week')
  })
})

describe('what Auto said', () => {
  it('holds Auto’s closing words on the card with the draft', async () => {
    await drafted(holdTurn(describeTurn), LEFT_OUT)
    expect(card()).toHaveTextContent(LEFT_OUT)
    expect(card()).toHaveAttribute('data-fate', 'open')
  })

  it('with no draft: Auto’s words, the line that no draft was made, Open Tools, and no band; dismissing returns to rest', async () => {
    const turn = holdTurn(describeTurn)
    renderPage()
    say(WHAT_TO_SEE, 'How many people visited this month?')
    await turn.play((h) => h.onWords('Nothing connected can show that.'))
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    await waitFor(() => expect(card()).toHaveAttribute('data-fate', 'no_change'))
    expect(card()).toHaveTextContent('Nothing connected can show that.')
    expect(card()).toHaveTextContent(NO_DRAFT_MADE)
    expect(card()).not.toHaveTextContent(AS_IT_WAS)
    expect(within(card()).getByRole('link', { name: OPEN_TOOLS })).toHaveAttribute('href', '/tools')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    fireEvent.click(within(card()).getByRole('button', { name: DISMISS }))
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    expect(screen.queryByText(DESCRIBE_THIS)).toBeNull()
  })
})

describe('saving, and discarding', () => {
  it('saves it marked as made by Auto, opens it, and leaves the outcome: who can see it now', async () => {
    api.makeDashboard.mockResolvedValue(savedChange('workspace', false))
    await kept(holdTurn(describeTurn))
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
    await kept(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: SAVE_DASHBOARD }))
    await waitFor(() => expect(router.push).toHaveBeenCalled())
    expect(useSavedOutcomeStore.getState().outcome?.sentence).toBe(SAVED_WAITING)
  })

  it('shows a refusal’s sentence and keeps the draft', async () => {
    api.makeDashboard.mockRejectedValue(refusal(422, 'A dashboard has a title of 1 to 120 characters.'))
    await kept(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: SAVE_DASHBOARD }))
    expect(await screen.findByRole('alert')).toHaveTextContent('A dashboard has a title of 1 to 120 characters.')
    expect(screen.getByRole('region', { name: DRAFT })).toBeInTheDocument()
    expect(router.push).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held?.draft.title).toBe(AUTO_DRAFT.title)
  })

  it('Discard asks first; keeping changing keeps the draft', async () => {
    await kept(holdTurn(describeTurn))
    fireEvent.click(within(screen.getByRole('region', { name: DRAFT })).getByRole('button', { name: DISCARD }))
    const ask = await screen.findByRole('alertdialog')
    fireEvent.click(within(ask).getByRole('button', { name: /keep/i }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(useDraftStore.getState().held?.draft.title).toBe(AUTO_DRAFT.title)
  })

  it('Discard while a change is being drafted stops that turn, and nothing brings the discarded draft back', async () => {
    const turn = holdTurn(describeTurn)
    await kept(turn)
    say(TELL_AUTO, 'Add the refunds')
    expect(turn.requests()).toHaveLength(2)
    await discardConfirmed()
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    await settled()
    expect(screen.queryByRole('button', { name: STOP })).toBeNull()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('Discard drops the draft and stores nothing', async () => {
    await kept(holdTurn(describeTurn))
    await discardConfirmed()
    expect(await screen.findByRole('button', { name: BUILD })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(api.makeDashboard).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held).toBeNull()
  })
})
