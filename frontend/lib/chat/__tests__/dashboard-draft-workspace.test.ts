/**
 * PRD-300 US-213 — a draft Auto hands over in a chat belongs to the workspace it was made in. useChatWithReceipts
 * stamps the draft it puts on the reply with the workspace current when the frame arrives, read at that moment (a
 * callback kept from an earlier render reads the workspace of now). `useChat` and the workspace are mocked as the
 * neighbouring tests do.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, renderHook } from '@testing-library/react'
import type { ChatMessage } from '@/types'

const chatState: { options?: { onData?: (part: unknown) => void }; messages: ChatMessage[] } = { messages: [] }
const workspaceState = vi.hoisted(() => {
  const state: { current: { workspace: { id: string } } } = { current: { workspace: { id: 'ws-1' } } }
  return state
})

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
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => workspaceState.current,
}))

import { DASHBOARD_ID, WORKED_DOCUMENT } from '@/lib/dashboards/__tests__/fixtures'
import { useChatWithReceipts } from '@/lib/chat/use-chat-with-receipts'

const DRAFT = { title: 'Orders this week', described_as: 'Orders this week', document: WORKED_DOCUMENT, dashboard_id: DASHBOARD_ID }
const FRAME = { type: 'tool-data', data: { dashboard_draft: DRAFT } }

function message(id: string, role: 'user' | 'assistant'): ChatMessage {
  return { id, role, content: '', parts: [] } as unknown as ChatMessage
}

afterEach(() => {
  cleanup()
  chatState.messages = []
  workspaceState.current = { workspace: { id: 'ws-1' } }
})

describe('the draft handed over in a chat', () => {
  it('is stamped with the workspace current when it arrives', () => {
    chatState.messages = [message('u', 'user'), message('a', 'assistant')]
    renderHook(() => useChatWithReceipts({ id: 'c1' }))
    chatState.options?.onData?.(FRAME)
    expect(chatState.messages[1].dashboardDraft).toEqual({ ...DRAFT, workspaceId: 'ws-1' })
  })

  it('is stamped with the workspace of now, even through a callback kept from before the workspace changed', () => {
    chatState.messages = [message('u', 'user'), message('a', 'assistant')]
    const view = renderHook(() => useChatWithReceipts({ id: 'c1' }))
    const kept = chatState.options?.onData
    workspaceState.current = { workspace: { id: 'ws-2' } }
    view.rerender()
    kept?.(FRAME)
    expect(chatState.messages[1].dashboardDraft).toEqual({ ...DRAFT, workspaceId: 'ws-2' })
  })
})
