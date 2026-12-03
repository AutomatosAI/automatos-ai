/**
 * PRD-287 D12 — the `model_key@1` part, read off the wire as the connect part is (turn-parts-connect-app.test.ts): the
 * live `turn_parts` frame and a saved reply's part. A part that is not what it says is left out, never thrown on; the
 * provider goes back in the key save's body, so only a provider slug is read. The part never carries a key.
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
  MODEL_KEY_LABEL_MAX,
  MODEL_KEY_REASON_MAX,
  MODEL_KEY_PART,
  liveTurnPartsFromToolData,
  modelKeysOfMessage,
  turnPartsOf,
} from '@/lib/chat/turn-parts'
import { useChatWithReceipts } from '@/lib/chat/use-chat-with-receipts'

afterEach(cleanup)

const OPENAI_PART = { type: 'model_key@1', provider: 'openai', label: 'OpenAI', needs_address: false, reason: 'So Writer can run on gpt-x.' }
const AZURE_PART = { type: 'model_key@1', provider: 'azure', label: 'Azure OpenAI', needs_address: true, reason: null }
const OPENAI = { provider: 'openai', label: 'OpenAI', needsAddress: false, reason: 'So Writer can run on gpt-x.' }
const AZURE = { provider: 'azure', label: 'Azure OpenAI', needsAddress: true, reason: null }
const toolData = (data: unknown) => ({ type: 'tool-data', data })
const message = (role: string, parts: unknown[], extra: Record<string, unknown> = {}) =>
  ({ id: `${role}-1`, role, parts, ...extra }) as unknown as ChatMessage

describe('the model_key@1 part', () => {
  it('is read with its provider, label, address flag and reason, each provider once, in order', () => {
    expect(MODEL_KEY_PART).toBe('model_key@1')
    expect(turnPartsOf([OPENAI_PART, AZURE_PART, { ...OPENAI_PART, label: 'Open AI' }])).toEqual({
      modelKeys: [OPENAI, AZURE],
    })
  })

  it("cuts the reason to the server's bound, as it cuts the label", () => {
    const part = { type: 'model_key@1', provider: 'openai', label: 'OpenAI', reason: ` ${'R'.repeat(200)} ` }
    expect(turnPartsOf([part]).modelKeys?.[0].reason).toBe('R'.repeat(MODEL_KEY_REASON_MAX))
    expect(MODEL_KEY_REASON_MAX).toBe(160)
  })

  it('trims, lower-cases the provider, cuts the label, and ignores unknown fields', () => {
    const part = { type: 'model_key@1', provider: ' OpenAI ', label: ` ${'L'.repeat(90)} `, extra: 'ignored', reason: '  ' }
    expect(turnPartsOf([part]).modelKeys).toEqual([
      { provider: 'openai', label: 'L'.repeat(MODEL_KEY_LABEL_MAX), needsAddress: false, reason: null },
    ])
    expect(turnPartsOf([{ type: 'model_key@1', provider: 'deepseek' }]).modelKeys).toEqual([
      { provider: 'deepseek', label: 'deepseek', needsAddress: false, reason: null },
    ])
  })

  it('reads needs_address as true only when it says true', () => {
    expect(turnPartsOf([{ ...AZURE_PART, needs_address: 'yes' }]).modelKeys?.[0].needsAddress).toBe(false)
  })

  it('leaves out a part with no provider, a malformed part, and keeps the rest, never throwing', () => {
    const bad = [
      { type: 'model_key@1' },
      { type: 'model_key@1', label: 'OpenAI' },
      { type: 'model_key@1', provider: '   ', label: 'OpenAI' },
      { type: 'model_key@1', provider: 42, label: 'OpenAI' },
      { type: 'model_key@1', provider: '../keys', label: 'OpenAI' },
      { type: 'model_key@1', provider: 'a'.repeat(65), label: 'Long' },
      { type: 'model_key@2', provider: 'openai', label: 'OpenAI' },
      null, 'model_key@1', [OPENAI_PART],
    ]
    expect(() => turnPartsOf(bad)).not.toThrow()
    expect(turnPartsOf(bad)).toEqual({})
    expect(turnPartsOf([...bad, OPENAI_PART]).modelKeys).toEqual([OPENAI])
  })
})

describe('the live frame and the saved reply', () => {
  it('a live turn_parts frame with only a key part is read', () => {
    expect(liveTurnPartsFromToolData(toolData({ turn_parts: [OPENAI_PART] }))).toEqual({ modelKeys: [OPENAI] })
    expect(liveTurnPartsFromToolData(toolData({ turn_parts: [{ type: 'model_key@1' }] }))).toBeUndefined()
  })

  it('useChatWithReceipts puts the live part on the reply being streamed', () => {
    chatState.messages = [message('user', [{ type: 'text', text: 'Use gpt-x for Writer' }]), message('assistant', [])]
    renderHook(() => useChatWithReceipts({ id: 'c1' }))

    chatState.options?.onData?.(toolData({ turn_parts: [OPENAI_PART] }))

    expect(chatState.messages[1].modelKeys).toEqual([OPENAI])
    expect(chatState.messages[0].modelKeys).toBeUndefined()
  })

  it('an assistant reply has them live from the frame, else from its saved parts; a user message never', () => {
    const saved = message('assistant', [{ type: 'text', text: 'Add an OpenAI key and I will switch Writer.' }, OPENAI_PART])
    expect(modelKeysOfMessage(saved)).toEqual([OPENAI])
    expect(modelKeysOfMessage(message('assistant', [], { modelKeys: [AZURE] }))).toEqual([AZURE])
    expect(modelKeysOfMessage(message('assistant', [{ type: 'text', text: 'Done.' }]))).toEqual([])
    expect(modelKeysOfMessage(message('user', [OPENAI_PART]))).toEqual([])
  })
})
