/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the `dashboard_card@1` part, read off the wire as the key card's part is
 * (turn-parts-model-key.test.ts): the live `turn_parts` frame and a saved reply's part. The contract is exactly
 * `{type, title, described_as, document}`, one card per reply (the last good one), at most 16 KiB; its document is a
 * root Stack with one tile and that tile's one feed, with no data model. A part that is not that is left out, never
 * thrown on, and the reply's other parts are kept.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, renderHook } from '@testing-library/react'
import type { ChatMessage } from '@/types'

const chatState: { options?: { onData?: (part: unknown) => void }; messages: ChatMessage[] } = { messages: [] }
vi.mock('@/lib/chat/hooks', () => ({
  useChat: (options: { onData?: (part: unknown) => void }) => {
    chatState.options = options
    return {
      messages: chatState.messages,
      setMessages: (next: (prev: ChatMessage[]) => ChatMessage[]) => {
        chatState.messages = next(chatState.messages)
      },
    }
  },
}))

import {
  DASHBOARD_CARD_MAX_BYTES,
  DASHBOARD_CARD_PART,
  DASHBOARD_CARD_SAID_MAX,
  DASHBOARD_CARD_TITLE_MAX,
  dashboardCardOfPart,
} from '@/lib/chat/dashboard-card-part'
import { dashboardCardOfMessage, liveTurnPartsFromToolData, turnPartsOf } from '@/lib/chat/turn-parts'
import { useChatWithReceipts } from '@/lib/chat/use-chat-with-receipts'
import { APP_CARD, APP_PART, BOARD_CARD, BOARD_PART, BOARD_TILE } from '@/lib/dashboards/__tests__/card-fixtures'

afterEach(cleanup)

const KEY_PART = { type: 'model_key@1', provider: 'openai', label: 'OpenAI' }
const toolData = (data: unknown) => ({ type: 'tool-data', data })
const message = (role: string, parts: unknown[], extra: Record<string, unknown> = {}) =>
  ({ id: `${role}-1`, role, parts, ...extra }) as unknown as ChatMessage

type Part = typeof BOARD_PART
const surfaceOf = (part: Part) => (part.document as { createSurface: Record<string, unknown> }).createSurface
const withSurface = (part: Part, changes: Record<string, unknown>): Part => ({
  ...part,
  document: { ...part.document, createSurface: { ...surfaceOf(part), ...changes } },
})
const componentsOf = (part: Part) => surfaceOf(part).components as Array<Record<string, unknown>>

describe('the dashboard_card@1 part', () => {
  it('is read with its title, the sentence and its document, exactly as the contract says', () => {
    expect(DASHBOARD_CARD_PART).toBe('dashboard_card@1')
    expect(DASHBOARD_CARD_MAX_BYTES).toBe(16 * 1024)
    expect(DASHBOARD_CARD_TITLE_MAX).toBe(120)
    expect(DASHBOARD_CARD_SAID_MAX).toBe(2000)
    expect(turnPartsOf([BOARD_PART])).toEqual({ dashboardCard: BOARD_CARD })
    expect(dashboardCardOfPart(APP_PART)).toEqual(APP_CARD)
  })

  it('keeps one card, the last good one, beside the reply’s other parts', () => {
    expect(turnPartsOf([BOARD_PART, KEY_PART, APP_PART, { type: 'dashboard_card@1' }])).toEqual({
      modelKeys: [{ provider: 'openai', label: 'OpenAI', needsAddress: false, reason: null }],
      dashboardCard: APP_CARD,
    })
  })

  it('trims the title and the sentence; a blank or absent sentence is null', () => {
    const card = dashboardCardOfPart({ ...BOARD_PART, title: '  Tasks by status ', described_as: '  graph our tasks  ' })
    expect(card?.title).toBe('Tasks by status')
    expect(card?.describedAs).toBe('graph our tasks')
    expect(dashboardCardOfPart({ ...BOARD_PART, described_as: '   ' })?.describedAs).toBeNull()
    const { described_as: _said, ...noSentence } = BOARD_PART
    expect(dashboardCardOfPart(noSentence)?.describedAs).toBeNull()
  })

  it('leaves out a part that breaks the contract, never throwing', () => {
    const [root, tile] = componentsOf(BOARD_PART)
    const bad = [
      { ...BOARD_PART, type: 'dashboard_card@2' },
      { ...BOARD_PART, title: '' },
      { ...BOARD_PART, title: 'T'.repeat(DASHBOARD_CARD_TITLE_MAX + 1) },
      { ...BOARD_PART, title: 42 },
      { ...BOARD_PART, described_as: 'S'.repeat(DASHBOARD_CARD_SAID_MAX + 1) },
      { ...BOARD_PART, described_as: 7 },
      { ...BOARD_PART, document: null },
      { ...BOARD_PART, document: { ...BOARD_PART.document, version: '0.9' } },
      withSurface(BOARD_PART, { catalogId: 'https://example.com/other.json' }),
      withSurface(BOARD_PART, { dataModel: { feeds: { [BOARD_TILE]: { data: { value: 3 } } } } }),
      withSurface(BOARD_PART, { components: [root, tile, { id: 'note', component: 'Text', text: 'More' }] }),
      withSurface(BOARD_PART, { components: [{ ...root, component: 'Columns' }, tile] }),
      withSurface(BOARD_PART, { components: [{ ...root, children: ['note'] }, { id: 'note', component: 'Text', text: 'x' }] }),
      withSurface(BOARD_PART, { components: [root, { ...tile, feed: 'elsewhere' }] }),
      withSurface(BOARD_PART, { metadata: { extensions: { app_automatos_feeds: { [BOARD_TILE]: {}, other: {} } } } }),
      null, 'dashboard_card@1', [BOARD_PART],
    ]
    expect(() => turnPartsOf(bad)).not.toThrow()
    for (const part of bad) expect(dashboardCardOfPart(part)).toBeUndefined()
    expect(turnPartsOf([...bad, BOARD_PART]).dashboardCard).toEqual(BOARD_CARD)
  })

  it('leaves out a part over 16 KiB of compact JSON, and keeps one just under it', () => {
    const size = (part: unknown) => new TextEncoder().encode(JSON.stringify(part)).length
    const padded = (extra: number) => withSurface(BOARD_PART, { metadata: { extensions: {
      app_automatos_feeds: (surfaceOf(BOARD_PART).metadata as { extensions: { app_automatos_feeds: unknown } }).extensions.app_automatos_feeds,
    }, note: 'n'.repeat(extra) } })
    const room = DASHBOARD_CARD_MAX_BYTES - size(padded(0))
    expect(size(padded(room))).toBe(DASHBOARD_CARD_MAX_BYTES)
    expect(dashboardCardOfPart(padded(room))).toBeDefined()
    expect(dashboardCardOfPart(padded(room + 1))).toBeUndefined()
  })
})

describe('the live frame and the saved reply', () => {
  it('a live turn_parts frame with only a card part is read; one with only a bad card is not', () => {
    expect(liveTurnPartsFromToolData(toolData({ turn_parts: [BOARD_PART] }))).toEqual({ dashboardCard: BOARD_CARD })
    expect(liveTurnPartsFromToolData(toolData({ turn_parts: [{ type: 'dashboard_card@1', title: 'x' }] }))).toBeUndefined()
  })

  it('useChatWithReceipts puts the live card on the reply being streamed', () => {
    chatState.messages = [message('user', [{ type: 'text', text: 'graph our tasks by status' }]), message('assistant', [])]
    renderHook(() => useChatWithReceipts({ id: 'c1' }))

    chatState.options?.onData?.(toolData({ turn_parts: [BOARD_PART] }))

    expect(chatState.messages[1].dashboardCard).toEqual(BOARD_CARD)
    expect(chatState.messages[0].dashboardCard).toBeUndefined()
  })

  it('an assistant reply has it live from the frame, else from its saved parts; a user message never', () => {
    expect(dashboardCardOfMessage(message('assistant', [{ type: 'text', text: 'Here it is.' }, BOARD_PART]))).toEqual(BOARD_CARD)
    expect(dashboardCardOfMessage(message('assistant', [BOARD_PART], { dashboardCard: APP_CARD }))).toEqual(APP_CARD)
    expect(dashboardCardOfMessage(message('assistant', [{ type: 'text', text: 'Done.' }]))).toBeUndefined()
    expect(dashboardCardOfMessage(message('user', [BOARD_PART]))).toBeUndefined()
  })
})
