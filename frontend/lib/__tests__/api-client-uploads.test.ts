/**
 * Every upload goes through apiClient.request, like any other call: the file is sent as multipart form data
 * with the workspace and the bearer, a refusal carries its status and the server's own words, a 401 is
 * reported to whoever listens for an ended session, and a sign-in token that never arrives sends nothing.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { apiClient, CLERK_TOKEN_TIMEOUT_MS, SESSION_EXPIRED_MESSAGE, type ApiHttpError } from '@/lib/api-client'
import { onUnauthorized } from '@/lib/api-unauthorized'

const WORKSPACE_ID = 'workspace-1'
const FILE = new File(['{}'], 'graph.json', { type: 'application/json' })

const UPLOADS: ReadonlyArray<[string, string, () => Promise<unknown>]> = [
  ['a document', '/api/documents/upload', () => apiClient.uploadDocument(FILE)],
  ['an attachment', '/api/attachments', () => apiClient.uploadAttachment(FILE)],
  ['a knowledge graph', '/api/knowledge/graph/import', () => apiClient.importBusinessGraph(FILE)],
]

function answerWith(status: number, body: unknown) {
  const send = vi.fn(async (_url: string, _init?: RequestInit) => new Response(JSON.stringify(body), {
    status, headers: { 'Content-Type': 'application/json' },
  }))
  vi.stubGlobal('fetch', send)
  return send
}

async function caught(promise: Promise<unknown>): Promise<ApiHttpError> {
  try {
    await promise
  } catch (error) {
    return error as ApiHttpError
  }
  throw new Error('expected the call to throw')
}

function sentBy(send: ReturnType<typeof answerWith>) {
  expect(send).toHaveBeenCalledTimes(1)
  const [url, init] = send.mock.calls[0]
  return { url: String(url), init, headers: init?.headers as Record<string, string>, form: init?.body as FormData }
}

beforeEach(() => {
  localStorage.setItem('last_active_workspace', WORKSPACE_ID)
  apiClient.setClerkTokenGetter(async () => 'jwt-123')
  vi.spyOn(console, 'log').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  vi.spyOn(console, 'error').mockImplementation(() => {})
})

afterEach(() => {
  localStorage.removeItem('last_active_workspace')
  apiClient.setClerkTokenGetter(async () => null)
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe.each(UPLOADS)('uploading %s', (_what, path, upload) => {
  it('sends the file as form data, with the workspace and the bearer', async () => {
    const send = answerWith(200, { ok: true })

    await expect(upload()).resolves.toEqual({ ok: true })

    const { url, init, headers, form } = sentBy(send)
    expect(url.endsWith(path)).toBe(true)
    expect(init?.method).toBe('POST')
    expect((form.get('file') as File).name).toBe(FILE.name)
    expect(headers['X-Workspace-ID']).toBe(WORKSPACE_ID)
    expect(headers['Authorization']).toBe('Bearer jwt-123')
    // The browser writes the multipart Content-Type itself, with its boundary.
    expect(headers).not.toHaveProperty('Content-Type')
  })

  it("throws a refusal with its status and the server's own words", async () => {
    answerWith(413, { detail: 'File too large (max 50MB)' })

    const error = await caught(upload())

    expect(error.status).toBe(413)
    expect(error.message).toBe('File too large (max 50MB)')
  })

  it('reports a 401, so the page can say the session ended', async () => {
    const body = { detail: 'Not authenticated' }
    answerWith(401, body)
    const heard = vi.fn()
    const stopListening = onUnauthorized(heard)

    const error = await caught(upload())
    stopListening()

    expect(heard).toHaveBeenCalledWith(body)
    expect(error.message).toBe(SESSION_EXPIRED_MESSAGE)
  })

  it('sends nothing when the sign-in token never arrives', async () => {
    vi.useFakeTimers()
    const send = answerWith(200, {})
    apiClient.setClerkTokenGetter(() => new Promise<string | null>(() => {}))

    const refused = caught(upload())
    await vi.advanceTimersByTimeAsync(CLERK_TOKEN_TIMEOUT_MS)

    expect((await refused).code).toBe('auth_token_timeout')
    expect(send).not.toHaveBeenCalled()
  })
})

describe('what goes with the file', () => {
  it("a document's description, tags and teams are fields of the form", async () => {
    const send = answerWith(200, {})

    await apiClient.uploadDocument(FILE, { description: 'Notes', tags: ['a', 'b'], team_access: ['finance'] })

    const { form } = sentBy(send)
    expect([form.get('description'), form.get('tags'), form.get('team_access')]).toEqual(['Notes', 'a,b', 'finance'])
  })

  it('a graph says whether it is merged into the one there', async () => {
    const send = answerWith(200, {})

    await apiClient.importBusinessGraph(FILE, true)

    expect(sentBy(send).form.get('merge')).toBe('true')
  })
})

describe('building the graph from the documents', () => {
  it("throws a refusal with its status and the server's own words", async () => {
    const send = answerWith(409, { detail: 'A build is already running.' })

    const error = await caught(apiClient.buildBusinessGraph())

    expect(error.status).toBe(409)
    expect(error.message).toBe('A build is already running.')
    const { url, init } = sentBy(send)
    expect(url.endsWith('/api/knowledge/graph/build')).toBe(true)
    expect(init?.method).toBe('POST')
  })
})
