/**
 * Regression test: sending a chat message over plain HTTP on a LAN IP
 * (non-secure context where `crypto.randomUUID` is unavailable, while
 * `crypto.getRandomValues` is still present).
 */
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const PAIRED_TOKEN = vi.hoisted(() => `amd_${'t'.repeat(43)}`)

vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn(), info: vi.fn() } }))
vi.mock('@/lib/auth-hooks', () => ({
  useAuth: () => ({ isLoaded: true, getToken: async () => PAIRED_TOKEN }),
}))

import { useChat } from '@/lib/chat/hooks'
import { messageText } from '@/lib/chat/message-text'

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/

function chatResponse(lines: string[]): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(new TextEncoder().encode(lines.map((line) => `${line}\n`).join('')))
      controller.close()
    },
  })
  return { ok: true, status: 200, headers: { get: () => null }, body } as unknown as Response
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('useChat sendMessage over plain HTTP (no crypto.randomUUID)', () => {
  it('appends the user bubble and posts to /api/chat when crypto.randomUUID is absent', async () => {
    const realCrypto = globalThis.crypto
    vi.stubGlobal('crypto', { getRandomValues: realCrypto.getRandomValues.bind(realCrypto) })
    const fetchMock = vi.fn(async () => chatResponse(['0:"Hello from Auto."']))
    vi.stubGlobal('fetch', fetchMock)

    const { result } = renderHook(() => useChat({ id: '' }))
    await act(async () => {
      await result.current.sendMessage({
        role: 'user',
        content: 'Hello Auto',
        parts: [{ type: 'text', text: 'Hello Auto' }],
      })
    })

    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit]
    expect(url).toBe('/api/chat')
    expect(init.method).toBe('POST')
    expect(init.headers).toMatchObject({
      Authorization: `Bearer ${PAIRED_TOKEN}`,
      'Content-Type': 'application/json',
    })
    expect(JSON.parse(String(init.body))).toMatchObject({
      message: { role: 'user', parts: [{ type: 'text', text: 'Hello Auto' }] },
    })

    expect(result.current.messages).toHaveLength(2)
    const [userMessage, assistantMessage] = result.current.messages
    expect(userMessage.role).toBe('user')
    expect(messageText(userMessage)).toBe('Hello Auto')
    expect(userMessage.id).toMatch(UUID_V4)
    expect(assistantMessage.role).toBe('assistant')
    expect(messageText(assistantMessage)).toBe('Hello from Auto.')
    expect(assistantMessage.id).toMatch(UUID_V4)
    expect(assistantMessage.id).not.toBe(userMessage.id)
  })
})
