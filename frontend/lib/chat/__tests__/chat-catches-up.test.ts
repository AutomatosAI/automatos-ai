/**
 * The chat hook and what the server saves (lib/chat/hooks.ts, lib/chat/awaited-reply.ts), over the real stream reader
 * and a stubbed /api/chat: a background message never brings back second copies of the turns sent on this page, one
 * saved while the event stream was down arrives once the stream is back, and a reply awaited after a reload arrives
 * without an event, or ends at once with Stop.
 */
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/types'

const api = vi.hoisted(() => ({ getChatMessages: vi.fn(), cancelChatTurn: vi.fn() }))

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('@/lib/chat/api', () => api)
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, getToken: async () => null }) }))

import {
  chatEndpoint, dataLine, endStream, posts, stream, turns, wordsLine,
} from '@/lib/chat-controller/__tests__/support/chat-wire'
import { STREAM_RESUMED_EVENT } from '@/hooks/board-changes'
import { useChat } from '@/lib/chat/hooks'

const CHAT_ID = 'c1'
const ASK = 'What is on today?'
const REPLY_ID = 'saved-reply'
const FIRST_LOOK_MS = 2_000
const GIVE_UP_MS = 5 * 60_000

const row = (id: string, role: 'user' | 'assistant', text: string, source: object | null = null) =>
  ({ id, role, parts: [{ type: 'text', text }], source }) as unknown as ChatMessage
const ASKED = row('saved-ask', 'user', ASK)
const REPLY = row(REPLY_ID, 'assistant', 'Two meetings.')
const VERDICT = row('b1', 'assistant', 'The run finished.', { origin: 'watcher', label: 'Auto · background' })

/** The turn's first frame, as streaming.py format_aisdk_chat_id writes it. */
const CHAT_ID_LINE = `d:${JSON.stringify({ type: 'chat-id', chatId: CHAT_ID, messageId: REPLY_ID })}`

const textOf = (message: ChatMessage) => (message.parts[0] as { text?: string } | undefined)?.text
const realSetTimeout = globalThis.setTimeout
/** Let promises settle while the hook's own timers are held. */
const settle = () => new Promise<void>((resolve) => realSetTimeout(resolve, 0))

async function tellPage(event: Event) {
  await act(async () => {
    window.dispatchEvent(event)
    await settle()
  })
}

const chatChanged = () => tellPage(new CustomEvent('automatos:chat-changed', { detail: { chat_id: CHAT_ID } }))
const streamResumed = () => tellPage(new Event(STREAM_RESUMED_EVENT))

// The hook imports this module when it first needs it; loaded here, so a held clock never waits on it.
beforeAll(async () => {
  await import('@/lib/chat/api')
})

beforeEach(() => {
  api.getChatMessages.mockReset()
  api.cancelChatTurn.mockReset().mockResolvedValue({ cancelled: true })
  vi.stubGlobal('fetch', chatEndpoint)
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  chatEndpoint.mockClear()
  turns.length = 0
  posts.length = 0
})

describe('a background message in a chat with turns sent on this page', () => {
  it('is added once, and no turn comes a second time', async () => {
    const { result } = renderHook(() => useChat({ id: CHAT_ID }))
    act(() => {
      void result.current.sendMessage(ASK)
    })
    await waitFor(() => expect(posts).toHaveLength(1))
    await stream(CHAT_ID_LINE, wordsLine('Two meetings.'))
    await endStream()

    api.getChatMessages.mockResolvedValue([ASKED, REPLY, VERDICT])
    await chatChanged()
    await waitFor(() => expect(result.current.messages).toHaveLength(3))
    expect(result.current.messages.map(textOf)).toEqual([ASK, 'Two meetings.', 'The run finished.'])
    expect(result.current.messages[1].id).toBe(REPLY_ID)
  })

  it('saved while the event stream was down, is added once when the stream is back', async () => {
    api.getChatMessages.mockResolvedValue([ASKED, REPLY, VERDICT])
    const { result } = renderHook(() => useChat({ id: CHAT_ID, initialMessages: [ASKED, REPLY] }))
    await streamResumed()
    await waitFor(() => expect(result.current.messages).toHaveLength(3))
    expect(api.getChatMessages).toHaveBeenCalledWith(CHAT_ID)

    await streamResumed()
    await waitFor(() => expect(api.getChatMessages).toHaveBeenCalledTimes(2))
    await act(settle)
    expect(result.current.messages.map(textOf)).toEqual([ASK, 'Two meetings.', 'The run finished.'])
  })

  it('landing mid-reply, leaves the message just sent alone and the reply still being written last', async () => {
    const { result } = renderHook(() => useChat({ id: CHAT_ID }))
    act(() => {
      void result.current.sendMessage(ASK)
    })
    await waitFor(() => expect(posts).toHaveLength(1))
    await stream(CHAT_ID_LINE, wordsLine('Two '))
    api.getChatMessages.mockResolvedValue([ASKED, VERDICT])
    await chatChanged()
    await waitFor(() => expect(result.current.messages).toHaveLength(3))
    await stream(wordsLine('meetings.'))
    await endStream()
    expect(result.current.messages.map(textOf)).toEqual([ASK, 'The run finished.', 'Two meetings.'])
  })

  it('the reply has its saved id on screen before the next frame is handed on', async () => {
    const shown: { messages: ChatMessage[] } = { messages: [] }
    const filedUnder: string[] = []
    const onData = () => filedUnder.push(shown.messages[shown.messages.length - 1].id)
    const { result } = renderHook(() => {
      const chat = useChat({ id: CHAT_ID, onData })
      shown.messages = chat.messages
      return chat
    })
    act(() => {
      void result.current.sendMessage(ASK)
    })
    await waitFor(() => expect(posts).toHaveLength(1))
    await stream(CHAT_ID_LINE, dataLine('tool-data', { documents: [] }))
    expect(filedUnder).toEqual([REPLY_ID])
    await endStream()
  })
})

describe('a reply awaited after a reload', () => {
  const open = () => renderHook(() => useChat({ id: CHAT_ID, initialMessages: [ASKED], initialAwaitingReply: true }))

  /** Move the hook's clock on, a second at a time, letting each look finish. */
  async function pass(ms: number) {
    for (let gone = 0; gone < ms; gone += 1_000) {
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1_000)
        await settle()
      })
    }
  }

  beforeEach(() => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] })
  })

  it('arrives without an event', async () => {
    api.getChatMessages.mockResolvedValueOnce([ASKED]).mockResolvedValue([ASKED, REPLY])
    const { result } = open()
    expect(result.current.isLoading).toBe(true)
    expect(result.current.messages).toHaveLength(2)
    await pass(FIRST_LOOK_MS)
    expect(result.current.isLoading).toBe(true)
    await pass(5 * FIRST_LOOK_MS)
    expect(result.current.isLoading).toBe(false)
    expect(result.current.messages).toEqual([ASKED, REPLY])
    const looks = api.getChatMessages.mock.calls.length
    await pass(20_000)
    expect(api.getChatMessages).toHaveBeenCalledTimes(looks)
  })

  it('is still awaited when a background message lands first', async () => {
    api.getChatMessages.mockResolvedValue([ASKED, VERDICT])
    const { result } = open()
    await pass(2 * FIRST_LOOK_MS)
    expect(result.current.awaitingReply).toBe(true)
    expect(result.current.messages.map((m) => textOf(m))).toEqual([ASK, 'The run finished.', undefined])
  })

  it('Stop ends the wait at once: no typing, nothing more asked, and the next message is sent', async () => {
    api.getChatMessages.mockResolvedValue([ASKED])
    const { result } = open()
    act(() => result.current.stop())
    expect(result.current.isLoading).toBe(false)
    expect(result.current.status).toBe('idle')
    expect(result.current.messages).toEqual([ASKED])
    await pass(20_000)
    expect(api.getChatMessages).not.toHaveBeenCalled()
    expect(api.cancelChatTurn).toHaveBeenCalledWith(CHAT_ID)
    await act(async () => {
      void result.current.sendMessage('Something else')
      await settle()
    })
    expect(posts).toHaveLength(1)
    await act(async () => {
      turns[0].end()
      await settle()
    })
  })

  it('that never comes is given up after five minutes, with ever fewer looks', async () => {
    api.getChatMessages.mockResolvedValue([ASKED])
    const { result } = open()
    await pass(GIVE_UP_MS + 5_000)
    expect(result.current.isLoading).toBe(false)
    expect(result.current.messages).toEqual([ASKED])
    expect(api.getChatMessages.mock.calls.length).toBeLessThan(30)
  })

  it('is given up after five minutes even when a look never comes back', async () => {
    api.getChatMessages.mockReturnValue(new Promise(() => {}))
    const { result } = open()
    await pass(GIVE_UP_MS - 5_000)
    expect(result.current.isLoading).toBe(true)
    await pass(10_000)
    expect(result.current.isLoading).toBe(false)
    expect(result.current.messages).toEqual([ASKED])
  })
})
