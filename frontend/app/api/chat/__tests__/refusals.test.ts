// @vitest-environment node
/** The chat's own route tells the person why the API refused a message, and keeps the server's failures to itself. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PATCH, POST } from '@/app/api/chat/route'

const GENERIC = { error: 'Chat proxy failed' }

function apiAnswers(status: number, body: string): void {
  vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { status, headers: { 'content-type': 'application/json' } })))
}

function ask(method: 'POST' | 'PATCH'): Promise<Response> {
  const request = new Request('https://app.example.test/api/chat', {
    method,
    body: '{}',
    headers: { 'content-type': 'application/json', authorization: 'Bearer a-token' },
  })
  return (method === 'POST' ? POST : PATCH)(request as never)
}

beforeEach(() => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe.each(['POST', 'PATCH'] as const)('%s on the chat route', (method) => {
  it.each([401, 403, 404, 409, 422])("hands back the API's own reason for a %i", async (status) => {
    const reason = { detail: 'This agent is paused.' }
    apiAnswers(status, JSON.stringify(reason))
    const answer = await ask(method)
    expect(answer.status).toBe(status)
    expect(answer.headers.get('content-type')).toBe('application/json')
    expect(await answer.json()).toEqual(reason)
  })

  it('says nothing of what went wrong inside the server', async () => {
    apiAnswers(500, JSON.stringify({ detail: 'relation "chats" does not exist' }))
    const answer = await ask(method)
    expect(answer.status).toBe(500)
    expect(await answer.json()).toEqual(GENERIC)
  })

  it("does not pass on a page that is not the API's", async () => {
    apiAnswers(413, '<html>Request Entity Too Large</html>')
    const answer = await ask(method)
    expect(answer.status).toBe(413)
    expect(await answer.json()).toEqual(GENERIC)
  })
})
