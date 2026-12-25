/**
 * Regression tests and repeatable benchmark for chat message memoization,
 * callback stability (`useChatWithReceipts` `reload`), and single-pass `turnPartsOf`.
 */
import { describe, it, expect, vi, afterEach, beforeEach } from 'vitest'
import { render, cleanup, act } from '@testing-library/react'
import React, { useState, useCallback } from 'react'
import type { ChatMessage } from '@/types'

vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() } }))
vi.mock('framer-motion', () => ({
  motion: { div: (p: any) => <div data-testid={p['data-testid']}>{p.children}</div> },
}))
vi.mock('../message-actions', () => ({ MessageActions: () => null }))
vi.mock('@/components/proactive/thread-cards', () => ({ ThreadCards: () => null }))

const useChatMockState: {
  setMessages?: React.Dispatch<React.SetStateAction<ChatMessage[]>>
  sendMessage: ReturnType<typeof vi.fn>
  isLoading: boolean
} = {
  sendMessage: vi.fn(),
  isLoading: false,
}

vi.mock('@/lib/chat/hooks', () => ({
  useChat: (options: { initialMessages?: ChatMessage[]; onData?: (part: unknown) => void }) => {
    const [messages, setMessages] = useState<ChatMessage[]>(() => options.initialMessages ?? [])
    useChatMockState.setMessages = setMessages
    // Mirror real useChat where sendMessage depends on onData (fresh per render in useChatWithReceipts)
    const sendMessage = useCallback(
      (content: unknown) => {
        useChatMockState.sendMessage(content)
      },
      [options.onData],
    )
    return {
      messages,
      setMessages,
      sendMessage,
      status: useChatMockState.isLoading ? 'streaming' : 'idle',
      stop: vi.fn(),
      isLoading: useChatMockState.isLoading,
      awaitingReply: false,
      usage: null,
      errorCode: null,
    }
  },
}))

import * as newestMessage from '@/components/proactive/newest-message'
import * as turnPartsMod from '@/lib/chat/turn-parts'
import { useChatWithReceipts } from '@/lib/chat/use-chat-with-receipts'
import { MessageWithReceipts } from '../message-with-receipts'
import { Message } from '../message'

const MARKDOWN_BODY = [
  '## Summary',
  '',
  'Here is a **Markdown** table and code snippet:',
  '',
  '| Metric | Value |',
  '| --- | --- |',
  '| Latency | `12ms` |',
  '| Throughput | `950 req/s` |',
  '',
  '- Item one with *emphasis*',
  '- Item two with [a link](https://example.com)',
].join('\n')

function makeCompletedAssistantMessage(index: number): ChatMessage {
  return {
    id: `hist-${index}`,
    role: 'assistant',
    content: '',
    parts: [
      { type: 'text', text: `${MARKDOWN_BODY}\n\nMessage #${index}` },
      { type: 'reply_chips@1', replies: ['Continue', 'Summarize'] },
      { type: 'follow_up@1', follow_up_id: index + 1, at: '2026-12-16T12:00:00Z' },
      { type: 'connect_app@1', app_name: 'GMAIL', display_name: 'Gmail' },
      { type: 'model_key@1', provider: 'openai', label: 'OpenAI', needs_address: false, reason: null },
    ],
  } as unknown as ChatMessage
}

function makeStreamingAssistantMessage(id: string, text: string): ChatMessage {
  return {
    id,
    role: 'assistant',
    content: text,
    parts: [{ type: 'text', text }],
  } as unknown as ChatMessage
}

function StreamingThreadHarness({
  initialMessages,
  onReloadCapture,
}: {
  initialMessages: ChatMessage[]
  onReloadCapture?: (reload: () => void) => void
}) {
  const { messages, setMessages, reload, isLoading } = useChatWithReceipts({
    id: 'bench-chat',
    initialMessages,
  })
  onReloadCapture?.(reload)
  return (
    <div>
      {messages.map((message, index) => (
        <MessageWithReceipts
          key={message.id}
          chatId="bench-chat"
          message={message}
          isLoading={isLoading && index === messages.length - 1}
          setMessages={setMessages}
          regenerate={reload}
        />
      ))}
    </div>
  )
}

beforeEach(() => {
  useChatMockState.sendMessage.mockReset()
  useChatMockState.isLoading = false
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('chat message streaming memoization & turnPartsOf optimization', () => {
  it('renders 50 completed assistant messages zero times while streaming 200 chunks into a new assistant message', () => {
    const historyCount = 50
    const tokenChunks = 200
    const completed = Array.from({ length: historyCount }, (_, i) => makeCompletedAssistantMessage(i))
    const streamingId = 'stream-active'
    const initial: ChatMessage[] = [
      ...completed,
      { id: 'user-last', role: 'user', content: 'Explain the plan', parts: [{ type: 'text', text: 'Explain the plan' }] } as ChatMessage,
      makeStreamingAssistantMessage(streamingId, ''),
    ]
    const completedIds = new Set(completed.map((m) => m.id))

    const renderSpy = vi.spyOn(newestMessage, 'useRenderedMessage')
    useChatMockState.isLoading = true

    render(<StreamingThreadHarness initialMessages={initial} />)

    // Initial mount renders each completed message once
    const initialCompletedRenders = renderSpy.mock.calls.filter(([, id]) => completedIds.has(id)).length
    expect(initialCompletedRenders).toBe(historyCount)

    // Clear counts and benchmark the 200 streamed text chunks
    renderSpy.mockClear()
    let accumulated = ''
    const startMs = performance.now()
    for (let i = 0; i < tokenChunks; i += 1) {
      accumulated += `tok${i} `
      act(() => {
        useChatMockState.setMessages?.((prev) =>
          prev.map((m) =>
            m.id === streamingId
              ? { ...m, content: accumulated, parts: [{ type: 'text', text: accumulated }] }
              : m,
          ),
        )
      })
    }
    const elapsedMs = performance.now() - startMs

    const completedRerendersDuringStream = renderSpy.mock.calls.filter(([, id]) => completedIds.has(id)).length
    const activeRendersDuringStream = renderSpy.mock.calls.filter(([, id]) => id === streamingId).length

    // Log repeatable benchmark metrics for before/after comparison
    console.info(
      `[bench 50msg x 200tok] completedRerenders=${completedRerendersDuringStream} activeRenders=${activeRendersDuringStream} durationMs=${elapsedMs.toFixed(2)}`,
    )

    expect(activeRendersDuringStream).toBe(tokenChunks)
    expect(completedRerendersDuringStream).toBe(0)
  }, 60_000)

  it('invokes turnPartsOf at most once per assistant message render in MessageWithReceipts', () => {
    const turnPartsSpy = vi.spyOn(turnPartsMod, 'turnPartsOf')
    const msg = makeCompletedAssistantMessage(0)
    const setMessages = vi.fn() as any
    const regenerate = vi.fn()

    const { rerender } = render(
      <MessageWithReceipts
        chatId="c1"
        message={msg}
        setMessages={setMessages}
        regenerate={regenerate}
      />,
    )

    expect(turnPartsSpy).toHaveBeenCalledTimes(1)

    // Re-rendering with identical props should not invoke turnPartsOf again
    rerender(
      <MessageWithReceipts
        chatId="c1"
        message={msg}
        setMessages={setMessages}
        regenerate={regenerate}
      />,
    )
    expect(turnPartsSpy).toHaveBeenCalledTimes(1)
  })

  it('keeps reload callback identity stable across message updates and targets latest messages when invoked', () => {
    const initial: ChatMessage[] = [
      { id: 'u1', role: 'user', content: 'First prompt', parts: [{ type: 'text', text: 'First prompt' }] } as ChatMessage,
      makeStreamingAssistantMessage('a1', 'First reply'),
    ]
    const reloadRefs: Array<() => void> = []

    render(
      <StreamingThreadHarness
        initialMessages={initial}
        onReloadCapture={(fn) => reloadRefs.push(fn)}
      />,
    )

    act(() => {
      useChatMockState.setMessages?.((prev) => [
        ...prev,
        { id: 'u2', role: 'user', content: 'Second prompt', parts: [{ type: 'text', text: 'Second prompt' }] } as ChatMessage,
        makeStreamingAssistantMessage('a2', 'Second reply'),
      ])
    })

    expect(reloadRefs.length).toBeGreaterThanOrEqual(2)
    // Every captured reload reference is identical
    for (const fn of reloadRefs) {
      expect(fn).toBe(reloadRefs[0])
    }

    // Invoking the very first captured reload targets the latest user prompt ('Second prompt')
    act(() => {
      reloadRefs[0]()
    })
    expect(useChatMockState.sendMessage).toHaveBeenCalledTimes(1)
    expect(useChatMockState.sendMessage).toHaveBeenCalledWith({
      role: 'user',
      content: 'Second prompt',
      parts: [{ type: 'text', text: 'Second prompt' }],
      askedAgain: 1,
    })
  })

  it('memoizes Message directly so unchanged props skip re-render', () => {
    const msg = makeCompletedAssistantMessage(1)
    const setMessages = vi.fn() as any
    const regenerate = vi.fn()
    // Verify Message is wrapped in React.memo
    expect((Message as any).$$typeof).toBe(Symbol.for('react.memo'))
    expect((MessageWithReceipts as any).$$typeof).toBe(Symbol.for('react.memo'))

    const { rerender } = render(
      <Message chatId="c1" message={msg} setMessages={setMessages} regenerate={regenerate} />,
    )
    rerender(
      <Message chatId="c1" message={msg} setMessages={setMessages} regenerate={regenerate} />,
    )
  })
})
