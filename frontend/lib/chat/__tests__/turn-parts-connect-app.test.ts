/**
 * PRD-286 W4 — the `connect_app@1` part, read off the wire as the follow-up part is (turn-parts.test.ts): the live
 * `turn_parts` frame (consumers/chatbot/turn_parts.py) and a saved reply's part. A part that is not what it says is
 * left out, never thrown on; the app's name goes into the connect route's path, so only a plain app name is read.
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
  CONNECT_APP_PART,
  connectAppsOfMessage,
  liveTurnPartsFromToolData,
  turnPartsOf,
} from '@/lib/chat/turn-parts'
import { useChatWithReceipts } from '@/lib/chat/use-chat-with-receipts'

afterEach(cleanup)

const GMAIL_PART = { type: 'connect_app@1', app_name: 'GMAIL', display_name: 'Gmail' }
const SLACK_PART = { type: 'connect_app@1', app_name: 'SLACK', display_name: 'Slack' }
const GMAIL = { appName: 'GMAIL', displayName: 'Gmail' }
const toolData = (data: unknown) => ({ type: 'tool-data', data })
const message = (role: string, parts: unknown[], extra: Record<string, unknown> = {}) =>
  ({ id: `${role}-1`, role, parts, ...extra }) as unknown as ChatMessage

describe('the connect_app@1 part', () => {
  it('is read with its app name and the name shown, each app once, in order', () => {
    expect(CONNECT_APP_PART).toBe('connect_app@1')
    expect(turnPartsOf([GMAIL_PART, SLACK_PART, { ...GMAIL_PART, display_name: 'Google Mail' }])).toEqual({
      connectApps: [GMAIL, { appName: 'SLACK', displayName: 'Slack' }],
    })
  })

  it('upper-cases and trims the app name, as the connect route reads it', () => {
    expect(turnPartsOf([{ ...GMAIL_PART, app_name: ' google_drive ', display_name: ' Google Drive ' }]).connectApps)
      .toEqual([{ appName: 'GOOGLE_DRIVE', displayName: 'Google Drive' }])
  })

  it('leaves out a malformed part and keeps the rest, never throwing', () => {
    const bad = [
      { type: 'connect_app@1' },
      { type: 'connect_app@1', app_name: 'GMAIL' },
      { type: 'connect_app@1', app_name: 'GMAIL', display_name: '  ' },
      { type: 'connect_app@1', app_name: 42, display_name: 'Gmail' },
      { type: 'connect_app@1', app_name: '', display_name: 'Gmail' },
      { type: 'connect_app@1', app_name: '../admin', display_name: 'Gmail' },
      { type: 'connect_app@1', app_name: 'GMAIL?x=1', display_name: 'Gmail' },
      { type: 'connect_app@1', app_name: 'A'.repeat(65), display_name: 'Long' },
      { type: 'connect_app@2', app_name: 'GMAIL', display_name: 'Gmail' },
      null, 'connect_app@1', [GMAIL_PART],
    ]
    expect(() => turnPartsOf(bad)).not.toThrow()
    expect(turnPartsOf(bad)).toEqual({})
    expect(turnPartsOf([...bad, GMAIL_PART]).connectApps).toEqual([GMAIL])
  })
})

describe('the live frame and the saved reply', () => {
  it('a live turn_parts frame with only a connect part is read', () => {
    expect(liveTurnPartsFromToolData(toolData({ turn_parts: [GMAIL_PART] }))).toEqual({ connectApps: [GMAIL] })
    expect(liveTurnPartsFromToolData(toolData({ turn_parts: [{ type: 'connect_app@1' }] }))).toBeUndefined()
  })

  it('useChatWithReceipts puts the live part on the reply being streamed', () => {
    chatState.messages = [message('user', [{ type: 'text', text: 'Email Ana' }]), message('assistant', [])]
    renderHook(() => useChatWithReceipts({ id: 'c1' }))

    chatState.options?.onData?.(toolData({ turn_parts: [GMAIL_PART] }))

    expect(chatState.messages[1].connectApps).toEqual([GMAIL])
    expect(chatState.messages[0].connectApps).toBeUndefined()
  })

  it('an assistant reply has them live from the frame, else from its saved parts; a user message never', () => {
    const saved = message('assistant', [{ type: 'text', text: 'Connect Gmail and I will send it.' }, GMAIL_PART])
    expect(connectAppsOfMessage(saved)).toEqual([GMAIL])
    expect(connectAppsOfMessage(message('assistant', [], { connectApps: [GMAIL] }))).toEqual([GMAIL])
    expect(connectAppsOfMessage(message('assistant', [{ type: 'text', text: 'Done.' }]))).toEqual([])
    expect(connectAppsOfMessage(message('user', [GMAIL_PART]))).toEqual([])
  })
})
