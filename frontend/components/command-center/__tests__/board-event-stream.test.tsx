/**
 * PRD-180 S1 (F090) — the Command Centre subscribes to the board SSE and stops
 * polling (vitest proxy for the browser AC; the loop is headless).
 *
 * Pins:
 *   1. The board query no longer sets an interval poll (`refetchInterval`) —
 *      real-time push replaces the 60s tick.
 *   2. `useBoardEventStream` opens a fetch stream to `/api/v1/tasks/stream` and
 *      invalidates the board react-query cache on each pushed `board_changed`.
 *   3. `parseSSEFrames` parses complete frames, drops heartbeat comments, and
 *      keeps a trailing partial frame in the buffer.
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { renderHook, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import React from 'react'

import { parseSSEFrames, useBoardEventStream } from '@/hooks/use-board-event-stream'

// ── Pure frame parser ───────────────────────────────────────────────────────

describe('parseSSEFrames', () => {
  it('parses a complete board_changed frame with JSON data', () => {
    const buffer =
      'event: board_changed\ndata: {"task_id":42,"status":"done"}\n\n'
    const { events, rest } = parseSSEFrames(buffer)
    expect(rest).toBe('')
    expect(events).toHaveLength(1)
    expect(events[0].event).toBe('board_changed')
    expect(events[0].data).toEqual({ task_id: 42, status: 'done' })
  })

  it('drops heartbeat comment frames (liveness only, no refresh)', () => {
    const { events } = parseSSEFrames(': hb\n\n')
    expect(events).toHaveLength(0)
  })

  it('keeps a trailing partial frame in the buffer for the next chunk', () => {
    const buffer =
      'event: board_changed\ndata: {"task_id":1}\n\nevent: board_changed\ndata: {"tas'
    const { events, rest } = parseSSEFrames(buffer)
    expect(events).toHaveLength(1)
    expect(rest).toContain('data: {"tas')
  })
})

// ── The subscription hook ───────────────────────────────────────────────────

// A controllable fake stream: emit() pushes an SSE chunk, close() ends it.
function makeFakeStream() {
  let controller: ReadableStreamDefaultController<Uint8Array> | null = null
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c
    },
  })
  return {
    body,
    emit(text: string) {
      controller?.enqueue(encoder.encode(text))
    },
    close() {
      controller?.close()
    },
  }
}

// Mock the api-client so the hook uses our fetch + a deterministic base URL.
const getAuthHeadersMock = vi.fn().mockResolvedValue({ Authorization: 'Bearer test' })
const getBaseUrlMock = vi.fn().mockReturnValue('https://api.test')
vi.mock('@/lib/api-client', () => ({
  apiClient: {
    getAuthHeaders: () => getAuthHeadersMock(),
    getBaseUrl: () => getBaseUrlMock(),
  },
}))

function wrapper(client: QueryClient) {
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return React.createElement(QueryClientProvider, { client }, children)
  }
}

describe('useBoardEventStream', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    getAuthHeadersMock.mockResolvedValue({ Authorization: 'Bearer test' })
    getBaseUrlMock.mockReturnValue('https://api.test')
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('opens a fetch stream to /api/v1/tasks/stream with auth headers', async () => {
    const stream = makeFakeStream()
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      body: stream.body,
    } as unknown as Response)
    vi.stubGlobal('fetch', fetchMock)

    const client = new QueryClient()
    renderHook(() => useBoardEventStream(true), { wrapper: wrapper(client) })

    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('https://api.test/api/v1/tasks/stream')
    expect((init as RequestInit).headers).toMatchObject({
      Authorization: 'Bearer test',
      Accept: 'text/event-stream',
    })
    stream.close()
  })

  it('invalidates the board query cache on a pushed board_changed event', async () => {
    const stream = makeFakeStream()
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      body: stream.body,
    } as unknown as Response)
    vi.stubGlobal('fetch', fetchMock)

    const client = new QueryClient()
    const invalidateSpy = vi.spyOn(client, 'invalidateQueries')

    renderHook(() => useBoardEventStream(true), { wrapper: wrapper(client) })
    await waitFor(() => expect(fetchMock).toHaveBeenCalled())

    // Server pushes a real board change.
    stream.emit('event: board_changed\ndata: {"task_id":7,"status":"in_progress"}\n\n')

    await waitFor(() =>
      expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['board'] }),
    )
    stream.close()
  })

  const connected = (body: ReadableStream<Uint8Array>) => ({ ok: true, body }) as unknown as Response
  const SYNC = 'event: board_changed\ndata: {"workspace_id":"ws-1"}\n\n'
  const changed = (id: number, status: string) => `event: board_changed\ndata: {"task_id":${id},"status":"${status}"}\n\n`

  /** Everything `automatos:<name>` told the page until the returned `stop` is called. */
  function hear(name: string) {
    const heard: unknown[] = []
    const listener = (event: Event) => void heard.push((event as CustomEvent).detail)
    window.addEventListener(`automatos:${name}`, listener)
    return { heard, stop: () => window.removeEventListener(`automatos:${name}`, listener) }
  }

  it('reads the board once for a burst of changes, and tells each ticket once, with its last change', async () => {
    const stream = makeFakeStream()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(connected(stream.body)))
    const client = new QueryClient()
    const invalidateSpy = vi.spyOn(client, 'invalidateQueries')
    const { heard, stop } = hear('board-changed')
    const { unmount } = renderHook(() => useBoardEventStream(true), { wrapper: wrapper(client) })
    await waitFor(() => expect(fetch).toHaveBeenCalled())

    stream.emit(changed(7, 'assigned') + changed(8, 'assigned') + changed(7, 'in_progress'))

    await waitFor(() => expect(heard).toHaveLength(2))
    expect(heard).toEqual([{ task_id: 7, status: 'in_progress' }, { task_id: 8, status: 'assigned' }])
    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    stop()
    unmount()
    expect(invalidateSpy).toHaveBeenCalledTimes(1)
    stream.close()
  })

  it.each([
    ['skips the opening frame when the page has just read the board', 0, 0],
    ['reads the board on the opening frame when what it shows is older', 20_000, 1],
  ])('%s', async (_name, age, reads) => {
    const stream = makeFakeStream()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(connected(stream.body)))
    const client = new QueryClient()
    client.setQueryData(['board', 'tasks', {}], { tasks: [] }, { updatedAt: Date.now() - age })
    const invalidateSpy = vi.spyOn(client, 'invalidateQueries')
    const suggestions = hear('suggestion-changed')
    const { unmount } = renderHook(() => {
      useQuery({ queryKey: ['board', 'tasks', {}], queryFn: async () => ({ tasks: [] }), staleTime: Infinity })
      useBoardEventStream(true)
    }, { wrapper: wrapper(client) })
    await waitFor(() => expect(fetch).toHaveBeenCalled())

    stream.emit(`${SYNC}event: suggestion_changed\ndata: {}\n\n`)
    await waitFor(() => expect(suggestions.heard).toHaveLength(1))  // both frames are read
    unmount()  // what is held is told at once
    expect(invalidateSpy).toHaveBeenCalledTimes(reads)
    suggestions.stop()
    stream.close()
  })

  it('says the stream resumed after a break, and reads the board again however fresh it is', async () => {
    const first = makeFakeStream()
    const second = makeFakeStream()
    const fetchMock = vi.fn().mockResolvedValueOnce(connected(first.body)).mockResolvedValue(connected(second.body))
    vi.stubGlobal('fetch', fetchMock)
    const client = new QueryClient()
    const invalidateSpy = vi.spyOn(client, 'invalidateQueries')
    const resumed = hear('stream-resumed')
    const { unmount } = renderHook(() => useBoardEventStream(true), { wrapper: wrapper(client) })
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1))
    expect(resumed.heard).toHaveLength(0)

    first.close()
    await waitFor(() => expect(resumed.heard).toHaveLength(1), { timeout: 3000 })
    expect(fetchMock).toHaveBeenCalledTimes(2)
    second.emit(SYNC)
    await waitFor(() => expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['board'] }), { timeout: 2000 })
    resumed.stop()
    unmount()
    second.close()
  })

  it('does not subscribe when disabled', async () => {
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
    const client = new QueryClient()
    renderHook(() => useBoardEventStream(false), { wrapper: wrapper(client) })
    // Give any async connect a tick — it must never fire.
    await new Promise((r) => setTimeout(r, 20))
    expect(fetchMock).not.toHaveBeenCalled()
  })
})

// ── The poll is gone ────────────────────────────────────────────────────────

describe('useBoardTasks polling removed (F090)', () => {
  it('use-board-tasks.ts no longer sets a refetchInterval', async () => {
    // Source-level assertion: the interval poll must be gone (real-time push
    // replaces it). Guards against a regression re-introducing the 60s tick.
    const fs = await import('node:fs')
    const path = await import('node:path')
    const src = fs.readFileSync(
      path.resolve(__dirname, '../../../hooks/use-board-tasks.ts'),
      'utf8',
    )
    expect(src).not.toContain('refetchInterval')
  })
})
