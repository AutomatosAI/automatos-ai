/**
 * PRD-300 US-214 and the "Tell Auto" bar (11 Dec) — changing an open dashboard by saying, for a manager, through the
 * bar pinned to its bottom. A sentence goes to Auto naming the dashboard by its title and id and the attached tiles by
 * their labels, never a figure; the change that comes back is drawn in place of the shown version, its tiles marked,
 * and is open until Keep (it joins the changes kept, and the band docks above the bar) or Undo (the document before
 * it, and the sentence back in the field). Sending while a change is open keeps it first; Stop applies nothing.
 * Tiles are attached from their menu or by "Attach a tile" and a click; the example chips come from the dashboard;
 * "Earlier" lists what became of each sentence; the two errors are said in the bar's words. Saving saves a version
 * (shown at once, or waiting); Discard asks first and saves nothing. The turn is mocked at `describeDashboard`'s
 * seam, and `apiClient` and the workspace as the neighbouring tests do.
 */
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'

import type { DescribeFn } from './draft-fixtures'

const api = vi.hoisted(() => ({
  draftDashboard: vi.fn(),
  saveDashboardVersion: vi.fn(),
  getDashboardSources: vi.fn(),
  getDashboardVersion: vi.fn(),
}))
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
import { DASHBOARD_ID, RECORD, SHOWN_VERSION, WORKED_DOCUMENT, readAnswer } from '@/lib/dashboards/__tests__/fixtures'
import { KEEP_THE_DRAFT, REPLACE_HELD_TITLE, REPLACE_IT } from '@/lib/dashboards/labels-chat-card'
import { NEWER_WHILE_EDITING } from '@/lib/dashboards/labels-in-place'
import { describeText } from '@/lib/dashboards/describe'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { removePart, setLabel } from '@/lib/dashboards/edit'
import {
  DISCARD,
  DRAFT,
  NEEDS_APPROVAL_NOTICE,
  NOTE_LABEL,
  NOTHING_ADDED,
  NO_DRAFT,
  SAVE_VERSION,
  SEND,
  SHOWN_NOW_OUTCOME,
  STOP,
  WAITING_BY_YOU,
  tileMenu,
} from '@/lib/dashboards/labels'
import {
  AS_IT_WAS,
  ASK_AUTO_ABOUT_TILE,
  ATTACH_A_TILE,
  AUTO_ANSWER,
  AUTO_UNREACHABLE,
  EARLIER_TITLE,
  EDIT_MY_SENTENCE,
  FATE_WORDS,
  IDEAS_FROM_DASHBOARD,
  KEEP,
  KIND_IDEAS,
  MANAGER_APPROVES,
  MARK_CHANGED,
  PROVIDER_DECLINED,
  STOPPED_NOTHING_CHANGED,
  TELL_AUTO,
  TELL_AUTO_NEXT,
  TILE_IDEAS,
  TRY_AGAIN,
  UNDO,
  detachTile,
  earlierCount,
  ideaFromApp,
  ideasForTile,
  keptChanges,
  keptTiles,
} from '@/lib/dashboards/labels-tell-auto'
import { parseDashboardAnswer } from '@/lib/dashboards/parse'
import type { DashboardAnswer, DashboardDraft, PageMessage } from '@/lib/dashboards/types'

import { ChangeBySaying, type ChangingByHand } from '../change-by-saying'
import { useSavedOutcomeStore } from '../saved-outcome'
import { useTellAuto } from '../use-tell-auto'
import {
  FIGURE,
  FIGURE_WORDS,
  StandInSurface,
  TABLE_ID,
  TABLE_LABEL,
  TILE_ID,
  TILE_LABEL,
  draftAnswerOf,
  handedMessages,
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
const SENTENCE = 'Count the orders by week'
const PROVIDER_SENTENCE = 'The agent could not finish this reply: the AI provider refused the request.'

function answerOf(overrides: Record<string, unknown> = {}): DashboardAnswer {
  const answer = parseDashboardAnswer({ ...readAnswer(FIGURE), ...overrides })
  if (answer === null) throw new Error('the fixture is not of its shape')
  return answer
}

/** The view with the bar's state, as the page's tools hold it. */
function Changes({ answer, editing = null }: { answer: DashboardAnswer; editing?: ChangingByHand | null }) {
  const tell = useTellAuto(answer)
  return <ChangeBySaying answer={answer} data={undefined} tile={TILE} tell={tell} editing={editing} renderShown={(tile) => <StandInSurface messages={answer.messages} tile={tile} />} />
}

function renderChanges(answer: DashboardAnswer = answerOf()) {
  return renderWithQuery(<Changes answer={answer} />)
}

function field(): HTMLTextAreaElement {
  const box = screen.getByLabelText(TELL_AUTO)
  if (!(box instanceof HTMLTextAreaElement)) throw new Error('the bar has no field')
  return box
}

function say(sentence: string) {
  fireEvent.change(field(), { target: { value: sentence } })
  fireEvent.keyDown(field(), { key: 'Enter' })
}

function card(): HTMLElement {
  return screen.getByRole('region', { name: AUTO_ANSWER })
}

function draftOf(document: PageMessage): DashboardDraft {
  return { ...CHANGED, document }
}

/** Sends a sentence and plays the draft Auto hands back; the change is drawn, open. */
async function answered(turn: HeldTurn, draft: DashboardDraft = CHANGED, sentence = SENTENCE) {
  say(sentence)
  await turn.play((h) => {
    h.onChatId('chat-9')
    h.onDraft(draft)
  })
  await turn.end({ kind: 'drafted', draft })
  await screen.findByRole('button', { name: KEEP })
}

async function changed(turn: HeldTurn, answer?: DashboardAnswer) {
  renderChanges(answer)
  await answered(turn)
}

async function kept(turn: HeldTurn, answer?: DashboardAnswer) {
  await changed(turn, answer)
  fireEvent.click(screen.getByRole('button', { name: KEEP }))
  return screen.findByRole('region', { name: DRAFT })
}

async function openMenu(label: string) {
  fireEvent.keyDown(screen.getByRole('button', { name: tileMenu(label) }), { key: 'Enter' })
  return screen.findByRole('menu')
}

async function discardConfirmed() {
  fireEvent.click(within(screen.getByRole('region', { name: DRAFT })).getByRole('button', { name: DISCARD }))
  const ask = await screen.findByRole('alertdialog')
  fireEvent.click(within(ask).getByRole('button', { name: DISCARD }))
}

beforeEach(() => {
  vi.stubGlobal('ResizeObserver', class {
    observe() {}
    unobserve() {}
    disconnect() {}
  })
  api.draftDashboard.mockImplementation(async (document: PageMessage) => draftAnswerOf(document, CHANGE_FIGURE))
  api.getDashboardSources.mockResolvedValue({ apps: [{ app: 'SHOP', label: 'Shop', read_actions: 3 }, { app: 'MAIL', label: 'Mail', read_actions: 2 }] })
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
  it('goes to Auto with the dashboard’s title and id and no figure; the card shows it and what Auto is doing', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say('Add the refunds')
    const request = turn.requests()[0]
    expect(request).toEqual({ sentence: 'Add the refunds', chatId: null, dashboard: { id: DASHBOARD_ID, title: RECORD.title, tileLabels: [] } })
    const sent = `${describeText(request)} ${JSON.stringify(request)}`
    expect(sent).toContain(RECORD.title)
    expect(sent).toContain(DASHBOARD_ID)
    for (const figure of [...FIGURE_WORDS, String(CHANGE_FIGURE)]) expect(sent).not.toContain(figure)
    expect(field()).toHaveValue('')
    expect(within(card()).getByTestId('card-sentence')).toHaveTextContent('Add the refunds')
    await turn.play((h) => h.onDoing('Trying Shop · List refunds'))
    expect(within(card()).getByTestId('working-line')).toHaveTextContent('Trying Shop · List refunds')
    expect(screen.getByRole('button', { name: STOP })).toBeInTheDocument()
  })

  it('makes the whole dashboard shimmer while Auto works with no tile attached', async () => {
    holdTurn(describeTurn)
    renderChanges()
    expect(screen.getByTestId('working-surface')).toHaveAttribute('data-changing', 'false')
    say('Add the refunds')
    expect(screen.getByTestId('working-surface')).toHaveAttribute('data-changing', 'true')
    expect(screen.getByTestId('surface-marks')).toBeEmptyDOMElement()
  })

  it('says Auto’s words, that nothing was added and that the dashboard is as it was, when no draft comes back', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say('Add payouts by week')
    await turn.play((h) => h.onWords('I could not get payouts by week: the payments app refused the request.'))
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    const answer = await screen.findByRole('region', { name: AUTO_ANSWER })
    expect(answer).toHaveTextContent('I could not get payouts by week: the payments app refused the request.')
    expect(answer).toHaveTextContent(NOTHING_ADDED)
    expect(answer).toHaveTextContent(AS_IT_WAS)
    expect(answer).toHaveAttribute('aria-live', 'polite')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    fireEvent.click(within(answer).getByRole('button', { name: EDIT_MY_SENTENCE }))
    expect(field()).toHaveValue('Add payouts by week')
    expect(field()).toHaveFocus()
  })
})

describe('the change that comes back, and the stack', () => {
  it('is read with the dashboard’s id and drawn with its figures, its tile marked changed, and open until Keep', async () => {
    await changed(holdTurn(describeTurn))
    expect(api.draftDashboard).toHaveBeenCalledWith(BY_WEEK, DASHBOARD_ID)
    expect(await screen.findByText(`figure ${CHANGE_FIGURE}`)).toBeInTheDocument()
    expect(screen.getByTestId('surface-marks')).toHaveTextContent(`${TILE_ID}:changed`)
    expect(card()).toHaveTextContent(MARK_CHANGED)
    expect(card()).toHaveTextContent('1 tile changed')
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(field()).toHaveAttribute('placeholder', TELL_AUTO_NEXT)
  })

  it('Keep moves it into the changes not saved: the band docks above the bar, the card closes, the focus is in the empty field', async () => {
    const band = await kept(holdTurn(describeTurn))
    expect(band).toHaveTextContent(keptChanges(1))
    expect(screen.getByTestId('surface-marks')).toHaveTextContent(`${TILE_ID}:kept`)
    expect(screen.queryByRole('region', { name: AUTO_ANSWER })).toBeNull()
    expect(field()).toHaveValue('')
    expect(field()).toHaveFocus()
    expect(useDraftStore.getState().held?.draft.document).toEqual(BY_WEEK)
  })

  it('Undo returns to the shown version and puts the sentence back in the field, selected', async () => {
    await changed(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: UNDO }))
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(useDraftStore.getState().held).toBeNull()
    expect(field()).toHaveValue(SENTENCE)
    expect(field()).toHaveFocus()
    expect([field().selectionStart, field().selectionEnd]).toEqual([0, SENTENCE.length])
    expect(screen.queryByRole('region', { name: AUTO_ANSWER })).toBeNull()
    expect(screen.getByRole('button', { name: earlierCount(1) })).toBeInTheDocument()
  })

  it('Undo after an earlier change was kept returns to that change, which stays', async () => {
    const turn = holdTurn(describeTurn)
    await kept(turn)
    const both = setLabel(BY_WEEK, TABLE_ID, 'Latest five orders').message
    await answered(turn, draftOf(both), 'Call the table the latest five')
    fireEvent.click(screen.getByRole('button', { name: UNDO }))
    await waitFor(() => expect(useDraftStore.getState().held?.draft.document).toEqual(BY_WEEK))
    expect(screen.getByRole('region', { name: DRAFT })).toHaveTextContent(keptChanges(1))
  })

  it('sending while a change is open keeps it first and continues the same chat', async () => {
    const turn = holdTurn(describeTurn)
    await changed(turn)
    say('Add the refunds')
    expect(turn.requests()[1]).toMatchObject({ sentence: 'Add the refunds', chatId: 'chat-9' })
    expect(screen.getByRole('region', { name: DRAFT })).toHaveTextContent(keptChanges(1))
    fireEvent.click(screen.getByRole('button', { name: earlierCount(1) }))
    const earlier = screen.getByRole('region', { name: EARLIER_TITLE })
    expect(earlier).toHaveTextContent(SENTENCE)
    expect(earlier).toHaveTextContent(keptTiles(1))
  })

  it('Stop applies nothing, even a draft that had arrived, and the sentence returns to the field', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(SENTENCE)
    await turn.play((h) => h.onDraft(CHANGED))
    fireEvent.click(screen.getByRole('button', { name: STOP }))
    expect(await within(await screen.findByRole('region', { name: AUTO_ANSWER })).findByText(STOPPED_NOTHING_CHANGED)).toBeInTheDocument()
    expect(useDraftStore.getState().held).toBeNull()
    expect(field()).toHaveValue(SENTENCE)
  })

  it('draws a tile the sentence takes out faded in its old place until Keep, marked leaving', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    await answered(turn, draftOf(removePart(WORKED_DOCUMENT, TABLE_ID).message), 'Take the table out')
    await waitFor(() => expect(screen.getByTestId('surface-parts')).toHaveTextContent(TABLE_ID))
    expect(screen.getByTestId('surface-marks')).toHaveTextContent(`${TABLE_ID}:leaving`)
    const [sent] = api.draftDashboard.mock.calls[0]
    expect(sent.createSurface.components.map((part: { id: string }) => part.id)).not.toContain(TABLE_ID)
    fireEvent.click(screen.getByRole('button', { name: KEEP }))
    await waitFor(() => expect(screen.getByTestId('surface-parts')).not.toHaveTextContent(TABLE_ID))
  })

  it('hands the tiles the same messages again while the next sentence is typed, so none is drawn again', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    await answered(turn, draftOf(removePart(WORKED_DOCUMENT, TABLE_ID).message), 'Take the table out')
    await waitFor(() => expect(screen.getByTestId('surface-parts')).toHaveTextContent(TABLE_ID))
    const drawnBefore = handedMessages.length
    fireEvent.change(field(), { target: { value: 'And count' } })
    fireEvent.change(field(), { target: { value: 'And count the refunds' } })
    const since = handedMessages.slice(drawnBefore)
    expect(since.length).toBeGreaterThan(0)
    expect(new Set([handedMessages[drawnBefore - 1], ...since]).size).toBe(1)
  })
})

describe('the change waiting, sent beside the sentence', () => {
  const OTHER_DASHBOARD = '00000000-0000-4000-8000-000000000099'

  it('sends none while only the saved version is shown', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(SENTENCE)
    expect('heldDocument' in turn.requests()[0]).toBe(false)
  })

  it('sends the change Auto drafted, open or kept, as it waited before the next sentence', async () => {
    const turn = holdTurn(describeTurn)
    await changed(turn)
    say('Add the refunds')
    expect(turn.requests()[1].heldDocument).toEqual(BY_WEEK)
    expect(describeText(turn.requests()[1])).not.toContain(JSON.stringify(BY_WEEK))
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    say('Add the payouts')
    expect(turn.requests()[2].heldDocument).toEqual(BY_WEEK)
  })

  it('sends a change made by hand from a tile’s menu', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    fireEvent.click(within(await openMenu(TABLE_LABEL)).getByRole('menuitem', { name: /Remove/ }))
    await screen.findByRole('region', { name: DRAFT })
    say('Add the refunds')
    expect(turn.requests()[0].heldDocument).toEqual(removePart(WORKED_DOCUMENT, TABLE_ID).message)
  })

  it('sends none for a change waiting for another dashboard, once the person says it may be replaced', async () => {
    useDraftStore.getState().hold({ workspaceId: 'ws-1', draft: { ...CHANGED, dashboard_id: OTHER_DASHBOARD }, chatId: null })
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(SENTENCE)
    expect(turn.requests()).toHaveLength(0)
    fireEvent.click(within(await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE })).getByRole('button', { name: REPLACE_IT }))
    await waitFor(() => expect(turn.requests()).toHaveLength(1))
    expect('heldDocument' in turn.requests()[0]).toBe(false)
  })

  it('keeps the other dashboard’s change when the person keeps it: nothing is sent and nothing replaced', async () => {
    const other = { workspaceId: 'ws-1', draft: { ...CHANGED, dashboard_id: OTHER_DASHBOARD }, chatId: null }
    useDraftStore.getState().hold(other)
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(SENTENCE)
    fireEvent.click(within(await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE })).getByRole('button', { name: KEEP_THE_DRAFT }))
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(turn.requests()).toHaveLength(0)
    expect(useDraftStore.getState().held).toEqual(other)
  })

  it('asks before a tile’s Remove replaces another dashboard’s change', async () => {
    const other = { workspaceId: 'ws-1', draft: { ...CHANGED, dashboard_id: OTHER_DASHBOARD }, chatId: null }
    useDraftStore.getState().hold(other)
    renderChanges()
    fireEvent.click(within(await openMenu(TABLE_LABEL)).getByRole('menuitem', { name: /Remove/ }))
    const question = await screen.findByRole('alertdialog', { name: REPLACE_HELD_TITLE })
    expect(useDraftStore.getState().held).toEqual(other)
    fireEvent.click(within(question).getByRole('button', { name: REPLACE_IT }))
    await waitFor(() => expect(useDraftStore.getState().held?.draft.dashboard_id).toBe(DASHBOARD_ID))
    expect(useDraftStore.getState().held?.baseVersion).toBe(SHOWN_VERSION)
  })
})

describe('attaching tiles', () => {
  it('attaches a tile from its menu: a chip in the bar, its outline, its ideas, and its label sent to Auto', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    const menu = await openMenu(TILE_LABEL)
    fireEvent.click(within(menu).getByRole('menuitem', { name: ASK_AUTO_ABOUT_TILE }))
    expect(await screen.findByTestId('attached-tiles')).toHaveTextContent(TILE_LABEL)
    expect(screen.getByTestId('surface-attached')).toHaveTextContent(TILE_ID)
    const chips = screen.getByRole('group', { name: ideasForTile(TILE_LABEL) })
    for (const idea of TILE_IDEAS.Stat) expect(within(chips).getByRole('button', { name: idea })).toBeInTheDocument()
    say('Compare to last week')
    expect(turn.requests()[0].dashboard).toEqual({ id: DASHBOARD_ID, title: RECORD.title, tileLabels: [TILE_LABEL] })
    expect(describeText(turn.requests()[0])).toContain(TILE_LABEL)
    expect(screen.getByTestId('surface-marks')).toHaveTextContent(`${TILE_ID}:changing`)
    expect(screen.getByTestId('working-surface')).toHaveAttribute('data-changing', 'false')
  })

  it('attaches several by "Attach a tile" and a click on each, and names them all to Auto', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    fireEvent.click(screen.getByRole('button', { name: ATTACH_A_TILE }))
    fireEvent.click(screen.getByRole('region', { name: TILE_LABEL }))
    fireEvent.click(screen.getByRole('button', { name: ATTACH_A_TILE }))
    fireEvent.click(screen.getByRole('region', { name: TABLE_LABEL }))
    expect(screen.getByTestId('surface-attached')).toHaveTextContent(`${TABLE_ID} ${TILE_ID}`)
    say('Show both by week')
    expect(turn.requests()[0].dashboard?.tileLabels).toEqual([TILE_LABEL, TABLE_LABEL])
    expect(describeText(turn.requests()[0])).toContain(`"${TILE_LABEL}" and "${TABLE_LABEL}"`)
  })

  it('detaches a tile by its chip’s button, and the last one by Backspace at the start of the field', async () => {
    renderChanges()
    fireEvent.click(within(await openMenu(TILE_LABEL)).getByRole('menuitem', { name: ASK_AUTO_ABOUT_TILE }))
    expect(await screen.findByTestId('attached-tiles')).toHaveTextContent(TILE_LABEL)
    fireEvent.click(screen.getByRole('button', { name: ATTACH_A_TILE }))
    fireEvent.click(screen.getByRole('region', { name: TABLE_LABEL }))
    fireEvent.click(screen.getByRole('button', { name: detachTile(TILE_LABEL) }))
    expect(screen.getByTestId('surface-attached')).toHaveTextContent(TABLE_ID)
    expect(screen.getByTestId('surface-attached')).not.toHaveTextContent(TILE_ID)
    field().setSelectionRange(0, 0)
    fireEvent.keyDown(field(), { key: 'Backspace' })
    expect(screen.getByTestId('surface-attached')).toBeEmptyDOMElement()
    expect(screen.queryByTestId('attached-tiles')).toBeNull()
  })
})

describe('attaching, and what ends it', () => {
  it('ends "Attach a tile" once the editor opens, so nothing is left waiting when it closes', () => {
    const answer = answerOf()
    function EditorToggle() {
      const [open, setOpen] = useState(false)
      const editing = open ? { editor: <p>The editor</p>, hand: null, leave: () => setOpen(false) } : null
      return (
        <>
          <button type="button" onClick={() => setOpen(!open)}>Toggle editor</button>
          <Changes answer={answer} editing={editing} />
        </>
      )
    }
    renderWithQuery(<EditorToggle />)
    fireEvent.click(screen.getByRole('button', { name: ATTACH_A_TILE }))
    expect(screen.getByRole('button', { name: ATTACH_A_TILE })).toHaveAttribute('aria-pressed', 'true')
    fireEvent.click(screen.getByRole('button', { name: 'Toggle editor' }))
    expect(screen.queryByRole('button', { name: ATTACH_A_TILE })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Toggle editor' }))
    expect(screen.getByRole('button', { name: ATTACH_A_TILE })).toHaveAttribute('aria-pressed', 'false')
  })

  it('drops a tile from the bar once the tile is gone, by whatever took it out', async () => {
    renderChanges()
    fireEvent.click(screen.getByRole('button', { name: ATTACH_A_TILE }))
    fireEvent.click(screen.getByRole('region', { name: TABLE_LABEL }))
    expect(await screen.findByTestId('attached-tiles')).toHaveTextContent(TABLE_LABEL)
    fireEvent.click(within(await openMenu(TABLE_LABEL)).getByRole('menuitem', { name: /Remove/ }))
    await screen.findByRole('region', { name: DRAFT })
    await waitFor(() => expect(screen.queryByTestId('attached-tiles')).toBeNull())
    expect(screen.getByTestId('surface-attached')).toBeEmptyDOMElement()
  })
})

describe('the example chips', () => {
  it('are built from the dashboard and the apps it does not read yet, and fill the field without sending', async () => {
    renderChanges()
    const chips = await screen.findByRole('group', { name: IDEAS_FROM_DASHBOARD })
    expect(await within(chips).findByRole('button', { name: ideaFromApp('Mail') })).toBeInTheDocument()
    expect(within(chips).queryByRole('button', { name: ideaFromApp('Shop') })).toBeNull()
    fireEvent.click(within(chips).getByRole('button', { name: KIND_IDEAS.Stat }))
    expect(field()).toHaveValue(KIND_IDEAS.Stat)
    expect(describeTurn).not.toHaveBeenCalled()
  })

  it('hide while Auto works and while a change is open, and come back after Keep', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    await screen.findByRole('group', { name: IDEAS_FROM_DASHBOARD })
    say(SENTENCE)
    expect(screen.queryByRole('group', { name: IDEAS_FROM_DASHBOARD })).toBeNull()
    await turn.play((h) => h.onDraft(CHANGED))
    await turn.end({ kind: 'drafted', draft: CHANGED })
    await screen.findByRole('button', { name: KEEP })
    expect(screen.queryByRole('group', { name: IDEAS_FROM_DASHBOARD })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: KEEP }))
    expect(await screen.findByRole('group', { name: IDEAS_FROM_DASHBOARD })).toBeInTheDocument()
  })
})

describe('Earlier', () => {
  it('lists the sentences of this version newest first with what became of each; one chosen goes back in the field', async () => {
    const turn = holdTurn(describeTurn)
    await kept(turn)
    say('Add payouts')
    await turn.end({ kind: 'no_draft', sentence: NO_DRAFT })
    say('Add refunds')
    await turn.end({ kind: 'failed', sentence: 'Auto could not be reached. Try again.', failure: 'unreachable' })
    fireEvent.click(screen.getByRole('button', { name: earlierCount(2) }))
    const items = within(screen.getByRole('region', { name: EARLIER_TITLE })).getAllByRole('button')
    expect(items.map((item) => item.textContent)).toEqual([
      expect.stringContaining(FATE_WORDS.no_change),
      expect.stringContaining(keptTiles(1)),
    ])
    fireEvent.click(items[1])
    expect(field()).toHaveValue(SENTENCE)
    expect(screen.queryByRole('region', { name: EARLIER_TITLE })).toBeNull()
  })

  it('clears when the change is discarded', async () => {
    await kept(holdTurn(describeTurn))
    expect(screen.getByRole('button', { name: earlierCount(1) })).toBeInTheDocument()
    await discardConfirmed()
    await waitFor(() => expect(screen.queryByRole('button', { name: earlierCount(1) })).toBeNull())
  })
})

describe('errors', () => {
  it('says Auto could not be reached, keeps the sentence in the field, and Try again resends it', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say('Show tasks per day by week')
    await turn.end({ kind: 'failed', sentence: 'Auto could not be reached. Try again.', failure: 'unreachable' })
    const answer = await screen.findByRole('region', { name: AUTO_ANSWER })
    expect(answer).toHaveTextContent(AUTO_UNREACHABLE)
    expect(field()).toHaveValue('Show tasks per day by week')
    fireEvent.click(within(answer).getByRole('button', { name: TRY_AGAIN }))
    expect(turn.requests()).toHaveLength(2)
    expect(turn.requests()[1].sentence).toBe('Show tasks per day by week')
  })

  it('says the AI provider declined the request, with the turn’s own sentence under it, and nothing changed', async () => {
    const turn = holdTurn(describeTurn)
    renderChanges()
    say(SENTENCE)
    await turn.play((h) => h.onDraft(CHANGED))
    await turn.end({ kind: 'failed', sentence: PROVIDER_SENTENCE, failure: 'refused' })
    const answer = await screen.findByRole('region', { name: AUTO_ANSWER })
    expect(answer).toHaveTextContent(PROVIDER_DECLINED)
    expect(answer).toHaveTextContent(PROVIDER_SENTENCE)
    expect(useDraftStore.getState().held).toBeNull()
    expect(field()).toHaveValue(SENTENCE)
  })
})

describe('the keyboard', () => {
  it('Shift+Enter adds a line and sends nothing; Escape stops while Auto works', async () => {
    holdTurn(describeTurn)
    renderChanges()
    fireEvent.change(field(), { target: { value: 'Add the refunds' } })
    fireEvent.keyDown(field(), { key: 'Enter', shiftKey: true })
    expect(describeTurn).not.toHaveBeenCalled()
    fireEvent.keyDown(field(), { key: 'Enter' })
    expect(describeTurn).toHaveBeenCalledTimes(1)
    fireEvent.keyDown(field(), { key: 'Escape' })
    expect(await screen.findByText(STOPPED_NOTHING_CHANGED)).toBeInTheDocument()
  })

  it('Escape closes Earlier, then leaves the field', async () => {
    await kept(holdTurn(describeTurn))
    fireEvent.click(screen.getByRole('button', { name: earlierCount(1) }))
    field().focus()
    fireEvent.keyDown(field(), { key: 'Escape' })
    expect(screen.queryByRole('region', { name: EARLIER_TITLE })).toBeNull()
    expect(field()).toHaveFocus()
    fireEvent.keyDown(field(), { key: 'Escape' })
    expect(field()).not.toHaveFocus()
  })

  it('labels every icon button, and Send is off while the field is empty', () => {
    renderChanges()
    expect(screen.getByRole('button', { name: SEND })).toBeDisabled()
    for (const button of within(screen.getByTestId('tell-auto-bar')).getAllByRole('button')) expect(button).toHaveAccessibleName()
  })
})

describe('a change held while someone saved a newer version', () => {
  const OLDER = 'b0c1d2e3-0000-4000-8000-000000000001'

  it('says so at once, and marks the change against the version it was made from', async () => {
    api.getDashboardVersion.mockResolvedValue({ version: OLDER, status: 'replaced', document: WORKED_DOCUMENT })
    useDraftStore.getState().hold({ workspaceId: 'ws-1', draft: CHANGED, chatId: null, baseVersion: OLDER })
    renderChanges()
    expect(await screen.findByText(NEWER_WHILE_EDITING)).toBeInTheDocument()
    await waitFor(() => expect(api.getDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, OLDER))
  })

  it('says nothing, and reads no other version, for a change made from the version shown now', async () => {
    useDraftStore.getState().hold({ workspaceId: 'ws-1', draft: CHANGED, chatId: null, baseVersion: SHOWN_VERSION })
    renderChanges()
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    expect(screen.queryByText(NEWER_WHILE_EDITING)).toBeNull()
    expect(api.getDashboardVersion).not.toHaveBeenCalled()
  })
})

describe('saving, and discarding', () => {
  it('saves the kept change as a version with its note, and the page says it is shown at once', async () => {
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', false, DASHBOARD_ID))
    const band = await kept(holdTurn(describeTurn))
    await screen.findByText(`figure ${CHANGE_FIGURE}`)
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    const row = await screen.findByTestId('save-version')
    fireEvent.change(within(row).getByLabelText(NOTE_LABEL), { target: { value: 'By week, not by day' } })
    fireEvent.click(within(row).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(SHOWN_NOW_OUTCOME)
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, BY_WEEK, 'By week, not by day', SHOWN_VERSION)
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('says, where approval is on, that a manager approves it, and after saving that it waits', async () => {
    api.saveDashboardVersion.mockResolvedValue(savedChange('workspace', true, DASHBOARD_ID))
    const band = await kept(holdTurn(describeTurn), answerOf({ needs_approval: true }))
    expect(band).toHaveTextContent(MANAGER_APPROVES)
    await screen.findByText(`figure ${CHANGE_FIGURE}`)
    fireEvent.click(within(band).getByRole('button', { name: SAVE_VERSION }))
    const row = await screen.findByTestId('save-version')
    expect(row).toHaveTextContent(NEEDS_APPROVAL_NOTICE)
    fireEvent.click(within(row).getByRole('button', { name: SAVE_VERSION }))
    expect(await screen.findByTestId('saved-outcome')).toHaveTextContent(WAITING_BY_YOU)
    expect(api.saveDashboardVersion).toHaveBeenCalledWith(DASHBOARD_ID, BY_WEEK, undefined, SHOWN_VERSION)
  })

  it('Discard asks first, then returns to the shown version and saves nothing', async () => {
    await kept(holdTurn(describeTurn))
    await discardConfirmed()
    await waitFor(() => expect(screen.queryByRole('region', { name: DRAFT })).toBeNull())
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(screen.getByTestId('surface-marks')).toBeEmptyDOMElement()
    expect(api.saveDashboardVersion).not.toHaveBeenCalled()
    expect(useDraftStore.getState().held).toBeNull()
  })

  it('Discard while another change is being drafted stops that turn, and nothing brings the change back', async () => {
    const turn = holdTurn(describeTurn)
    await kept(turn)
    say('Add the refunds')
    expect(turn.requests()).toHaveLength(2)
    await discardConfirmed()
    await waitFor(() => expect(screen.queryByRole('button', { name: STOP })).toBeNull())
    await settled()
    expect(screen.queryByRole('region', { name: DRAFT })).toBeNull()
    expect(await screen.findByText(`figure ${FIGURE}`)).toBeInTheDocument()
    expect(useDraftStore.getState().held).toBeNull()
  })
})

describe('Remove, from a tile’s menu', () => {
  it('takes the tile out by the page’s own edit, as a change kept like any other', async () => {
    renderChanges()
    fireEvent.click(within(await openMenu(TABLE_LABEL)).getByRole('menuitem', { name: /Remove/ }))
    expect(await screen.findByRole('region', { name: DRAFT })).toBeInTheDocument()
    await waitFor(() => expect(api.draftDashboard).toHaveBeenCalled())
    const [document, dashboardId] = api.draftDashboard.mock.calls[0]
    expect(dashboardId).toBe(DASHBOARD_ID)
    expect(document.createSurface.components.map((part: { id: string }) => part.id)).not.toContain(TABLE_ID)
    expect(describeTurn).not.toHaveBeenCalled()
  })

  it('says why a tile in a row of two cannot be removed, and changes nothing', async () => {
    renderChanges()
    fireEvent.click(within(await openMenu(TILE_LABEL)).getByRole('menuitem', { name: /Remove/ }))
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
