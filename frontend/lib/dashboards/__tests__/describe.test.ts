/**
 * PRD-300 US-209 — describing a dashboard: the turn's text and page context, what the handlers hear as it streams,
 * and how it ends. The transport is a stand-in sender: nothing reaches the network.
 */
import { describe, expect, it, vi } from 'vitest'

import type { ChatTurnHandlers, ChatTurnOutcome, ChatTurnRequest } from '@/lib/chat/turn-stream'
import { describeContext, describeDashboard, describeHeld, describeText, type DescribeRequest } from '../describe'
import { DASHBOARD_ID, WORKED_DOCUMENT } from './fixtures'

const NEW: DescribeRequest = { sentence: 'Orders this week', chatId: null }
const CHANGE: DescribeRequest = {
  sentence: 'by week, not by day',
  chatId: 'c-1',
  dashboard: { id: DASHBOARD_ID, title: 'Orders', tileLabels: ['Orders by day'] },
}
const DRAFT = { title: 'Orders', described_as: 'Orders this week', document: WORKED_DOCUMENT, dashboard_id: null }

/** A sender that plays `steps` to the handlers, then ends with `outcome`. */
function sender(steps: (handlers: ChatTurnHandlers) => void, outcome: ChatTurnOutcome = { kind: 'finished' }) {
  return vi.fn(async (_request: ChatTurnRequest, handlers: ChatTurnHandlers) => {
    steps(handlers)
    return outcome
  })
}

function handlers() {
  return { onChatId: vi.fn(), onDoing: vi.fn(), onWords: vi.fn(), onDraft: vi.fn() }
}

describe('the turn', () => {
  it('asks for a new dashboard from the Dashboards page', () => {
    expect(describeText(NEW)).toBe('Draft a dashboard: Orders this week')
    expect(describeContext(NEW)).toEqual({ page: 'dashboards', route: '/dashboards' })
  })

  it('names the open dashboard and the selected tile for a change', () => {
    expect(describeText(CHANGE)).toBe(`On the dashboard "Orders" (${DASHBOARD_ID}), change the tile "Orders by day": by week, not by day`)
    expect(describeText({ ...CHANGE, dashboard: { id: DASHBOARD_ID, title: 'Orders' } })).toBe(
      `Change the dashboard "Orders" (${DASHBOARD_ID}): by week, not by day`,
    )
    expect(describeContext(CHANGE).selected).toEqual({ type: 'dashboard', id: DASHBOARD_ID })
  })

  it('names every tile attached to the sentence, in order', () => {
    const two = { ...CHANGE, dashboard: { id: DASHBOARD_ID, title: 'Orders', tileLabels: ['Orders by day', 'Refunds'] } }
    expect(describeText(two)).toBe(
      `On the dashboard "Orders" (${DASHBOARD_ID}), change the tiles "Orders by day" and "Refunds": by week, not by day`,
    )
  })

  it('sends a typed turn with the text and the context', async () => {
    const send = sender(() => undefined)
    await describeDashboard(CHANGE, handlers(), new AbortController().signal, send)
    expect(send.mock.calls[0][0]).toMatchObject({ chatId: 'c-1', spokenMode: false, text: describeText(CHANGE) })
    expect(send.mock.calls[0][0].context?.page).toBe('dashboards')
  })
})

describe('the change waiting for the open dashboard', () => {
  it('goes beside the sentence as the held dashboard: its id and the document, never in the words or the context', async () => {
    const send = sender(() => undefined)
    await describeDashboard({ ...CHANGE, heldDocument: WORKED_DOCUMENT }, handlers(), new AbortController().signal, send)
    const sent = send.mock.calls[0][0]
    expect(sent.heldDashboard).toEqual({ id: DASHBOARD_ID, document: WORKED_DOCUMENT })
    expect(sent.text).toBe(describeText(CHANGE))
    expect(sent.context).toEqual(describeContext(CHANGE))
  })

  it('is left out when none waits, and for a new dashboard', async () => {
    const send = sender(() => undefined)
    await describeDashboard(CHANGE, handlers(), new AbortController().signal, send)
    await describeDashboard({ ...NEW, heldDocument: WORKED_DOCUMENT }, handlers(), new AbortController().signal, send)
    expect('heldDashboard' in send.mock.calls[0][0]).toBe(false)
    expect('heldDashboard' in send.mock.calls[1][0]).toBe(false)
    expect(describeHeld(CHANGE)).toBeUndefined()
  })
})

describe('what the handlers hear, and the outcome', () => {
  it('hears what Auto is doing, its words, the chat and the draft', async () => {
    const told = handlers()
    const send = sender((h) => {
      h.onChatId('c-new')
      h.onProgress?.('Reading the shop.')
      h.onNarration?.('Let me look.')
      h.onText('Here it is.')
      h.onToolData?.({ other: 1, dashboard_draft: DRAFT })
    })
    const outcome = await describeDashboard(NEW, told, new AbortController().signal, send)
    expect(told.onChatId).toHaveBeenCalledWith('c-new')
    expect(told.onDoing.mock.calls).toEqual([['Reading the shop.'], ['Let me look.']])
    expect(told.onWords).toHaveBeenCalledWith('Here it is.')
    expect(told.onDraft).toHaveBeenCalledWith(DRAFT)
    expect(outcome).toEqual({ kind: 'drafted', draft: DRAFT })
  })

  it('ignores tool data without a draft, and says so when the turn ends without one', async () => {
    const outcome = await describeDashboard(NEW, handlers(), new AbortController().signal, sender((h) => h.onToolData?.({ receipts: [] })))
    expect(outcome).toEqual({ kind: 'no_draft', sentence: 'Auto answered without a dashboard. Say a little more about what you want to see.' })
  })

  it('refuses a malformed draft', async () => {
    const told = handlers()
    const send = sender((h) => h.onToolData?.({ dashboard_draft: { title: 'Orders' } }))
    const outcome = await describeDashboard(NEW, told, new AbortController().signal, send)
    expect(told.onDraft).not.toHaveBeenCalled()
    expect(outcome).toEqual({ kind: 'unreadable', sentence: "Auto's draft could not be read. Ask Auto again." })
  })

  it("says the turn's own sentence when it fails, and when it is stopped", async () => {
    const failed = sender(() => undefined, { kind: 'failed', reason: 'turn', message: 'The model stopped answering.' })
    await expect(describeDashboard(NEW, handlers(), new AbortController().signal, failed)).resolves.toEqual({
      kind: 'failed', sentence: 'The model stopped answering.', failure: 'turn',
    })
    const unreached = sender(() => undefined, { kind: 'failed', reason: 'network', message: null })
    await expect(describeDashboard(NEW, handlers(), new AbortController().signal, unreached)).resolves.toEqual({
      kind: 'failed', sentence: 'Auto could not be reached. Try again.', failure: 'unreachable',
    })
    const refusedHttp = sender(() => undefined, { kind: 'failed', reason: 'turn', message: null })
    await expect(describeDashboard(NEW, handlers(), new AbortController().signal, refusedHttp)).resolves.toMatchObject({
      failure: 'unreachable',
    })
    const declined = sender(() => undefined, {
      kind: 'failed', reason: 'turn', message: 'The agent could not finish this reply.', code: 'provider_failed',
    })
    await expect(describeDashboard(NEW, handlers(), new AbortController().signal, declined)).resolves.toEqual({
      kind: 'failed', sentence: 'The agent could not finish this reply.', failure: 'refused',
    })
    const stopped = sender(() => undefined, { kind: 'aborted' })
    await expect(describeDashboard(NEW, handlers(), new AbortController().signal, stopped)).resolves.toEqual({
      kind: 'stopped', sentence: 'Stopped. Nothing is saved.',
    })
  })
})
