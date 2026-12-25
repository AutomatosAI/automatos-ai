/** A send the API refuses: the person reads the API's own reason, and the status with the body when it gives none. */
import { act, renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const toastError = vi.hoisted(() => vi.fn())

vi.mock('sonner', () => ({ toast: { error: toastError, success: vi.fn(), info: vi.fn() } }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, getToken: async () => null }) }))

import { chatEndpoint, posts, wire } from '@/lib/chat-controller/__tests__/support/chat-wire'
import { useChat } from '@/lib/chat/hooks'

const PAUSED = 'This agent is paused.'
const GENERIC = JSON.stringify({ error: 'Chat proxy failed' })

async function toastAfter(status: number, body: string): Promise<unknown> {
  wire.refusal = { status, body }
  const { result } = renderHook(() => useChat({ id: 'c1' }))
  act(() => {
    void result.current.sendMessage('Hello')
  })
  await waitFor(() => expect(result.current.status).toBe('error'))
  expect(toastError).toHaveBeenCalledTimes(1)
  return toastError.mock.calls[0][0]
}

beforeEach(() => {
  toastError.mockReset()
  vi.stubGlobal('fetch', chatEndpoint)
})

afterEach(() => {
  vi.unstubAllGlobals()
  chatEndpoint.mockClear()
  posts.length = 0
  wire.refusal = null
})

describe('a refused send', () => {
  it.each([
    ['text', PAUSED],
    ['an object with a message', { code: 'agent_paused', message: PAUSED }],
  ])('says the reason alone when the detail is %s', async (_kind, detail) => {
    expect(await toastAfter(409, JSON.stringify({ detail }))).toBe(PAUSED)
  })

  it.each([
    ['a failure inside the server', 500, GENERIC],
    ['a detail with no words of its own', 402, JSON.stringify({ detail: { code: 'credits_exhausted' } })],
    ['an empty detail', 400, JSON.stringify({ detail: ' ' })],
    ['a body that is not JSON', 413, 'Request Entity Too Large'],
  ])('keeps the status and the body for %s', async (_kind, status, body) => {
    expect(await toastAfter(status, body)).toBe(`Chat request failed (${status}): ${body}`)
  })

  it('says the status alone when there is no body', async () => {
    expect(await toastAfter(502, '')).toBe('Chat request failed (502)')
  })
})
