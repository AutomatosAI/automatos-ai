/**
 * PRD-180 S1 (F090) — real-time board subscription.
 *
 * Replaces the Command Centre's board polling: instead of refetching every 60s,
 * this subscribes to the backend's LISTEN/NOTIFY-backed SSE
 * (`GET /api/v1/tasks/stream`) and invalidates the board react-query cache the
 * moment the server pushes a `board_changed` event — so a status change shows
 * sub-second, not on a poll tick.
 *
 * Native `EventSource` can't set the `Authorization` header the hybrid auth
 * requires, so this reads the stream via `fetch` + a `ReadableStream` reader
 * (which CAN carry `apiClient.getAuthHeaders()`), parses SSE frames, and drives
 * cache invalidation. It reconnects with backoff if the stream drops, and tears
 * the connection down on unmount.
 *
 * PRD-268 US-W01b: where each frame goes is lib/live/route-frame.ts; opening
 * the stream, its read loop and its reconnects are the module-level helpers
 * below, so the hook stays short. The board_changed frames are gathered first
 * (hooks/board-changes.ts), so a burst of ticket changes is one board read.
 */

import { useEffect, useRef } from 'react'
import { useQueryClient, type QueryClient } from '@tanstack/react-query'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { agentQueryKeys } from '@/hooks/use-agent-api'
import { BOARD_CHANGED_FRAME, STREAM_RESUMED_EVENT, gatherBoardChanges, ticketOf } from '@/hooks/board-changes'
import { boardQueryKeys } from '@/hooks/use-board-tasks'
import { needsYouQueryKeys } from '@/hooks/use-needs-you'
import { suggestionQueryKeys } from '@/hooks/use-suggestions'
import { routeFrame, type FrameSinks, type StreamFrame } from '@/lib/live/route-frame'

const STREAM_ENDPOINT = '/api/v1/tasks/stream'
const RECONNECT_MIN_MS = 1000
const RECONNECT_MAX_MS = 30000
/** A read this recent already shows what the stream's opening frame asks for. */
const JUST_READ_MS = 2000
/** What the page reads again on a board change. */
const boardFollowers = () => [boardQueryKeys.all, needsYouQueryKeys.all, agentQueryKeys.fleet, suggestionQueryKeys.all]

/**
 * Parse a chunk of accumulated SSE text into complete frames, returning the
 * frames plus any trailing partial frame still in the buffer. Pure — no I/O.
 */
export function parseSSEFrames(buffer: string): { events: StreamFrame[]; rest: string } {
  const events: StreamFrame[] = []
  // Frames are separated by a blank line. Keep the trailing (possibly partial)
  // segment in the buffer for the next chunk.
  const segments = buffer.split('\n\n')
  const rest = segments.pop() ?? ''

  for (const segment of segments) {
    const trimmed = segment.trim()
    if (!trimmed || trimmed.startsWith(':')) {
      // Blank or a heartbeat comment (`: hb`) — liveness only, no refresh.
      continue
    }
    let eventName = 'message'
    const dataLines: string[] = []
    for (const line of trimmed.split('\n')) {
      if (line.startsWith('event:')) {
        eventName = line.slice('event:'.length).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice('data:'.length).trim())
      }
    }
    let data: unknown = null
    if (dataLines.length > 0) {
      try {
        data = JSON.parse(dataLines.join('\n'))
      } catch {
        data = dataLines.join('\n')
      }
    }
    events.push({ event: eventName, data })
  }
  return { events, rest }
}

/** Open the stream with the caller's auth headers; throws when it isn't answered with a body. */
async function openStream(signal: AbortSignal): Promise<ReadableStream<Uint8Array>> {
  const headers = await apiClient.getAuthHeaders()
  const url = `${apiClient.getBaseUrl()}${STREAM_ENDPOINT}`
  const response = await fetch(url, {
    method: 'GET',
    headers: { ...headers, Accept: 'text/event-stream' },
    signal,
  })
  if (!response.ok || !response.body) {
    throw new Error(`board stream failed: ${response.status}`)
  }
  return response.body
}

/** Read the stream's frames, handing each to `onFrame`, until it ends or `cancelled()` says stop. */
async function readFrames(
  body: ReadableStream<Uint8Array>,
  onFrame: (frame: StreamFrame) => void,
  cancelled: () => boolean,
): Promise<void> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (!cancelled()) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const { events, rest } = parseSSEFrames(buffer)
    buffer = rest
    events.forEach(onFrame)
  }
}

/** The wait before reconnect attempt `attempt`: capped exponential backoff. */
function backoffMs(attempt: number): number {
  return Math.min(RECONNECT_MIN_MS * 2 ** attempt, RECONNECT_MAX_MS)
}

interface StreamHandlers {
  readonly onFrame: (frame: StreamFrame) => void
  /** Connected again after a break: what was sent in between never came. */
  readonly onResumed: () => void
}

/** Keeps the stream open, reconnecting with backoff when it drops, until the returned function is called. */
function keepStreamOpen({ onFrame, onResumed }: StreamHandlers): () => void {
  let cancelled = false
  let controller: AbortController | null = null
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let attempt = 0
  let interrupted = false

  const connect = async () => {
    if (cancelled) return
    controller = new AbortController()
    try {
      const body = await openStream(controller.signal)
      // Connected — reset backoff.
      attempt = 0
      if (interrupted && !cancelled) onResumed()
      await readFrames(body, onFrame, () => cancelled)
    } catch (err) {
      // AbortError is our own teardown — not a failure to log or retry.
      if (cancelled || (err instanceof DOMException && err.name === 'AbortError')) {
        return
      }
      // Real drop — schedule a reconnect with capped exponential backoff.
    } finally {
      controller = null
    }

    if (!cancelled) {
      interrupted = true
      reconnectTimer = setTimeout(connect, backoffMs(attempt))
      attempt += 1
    }
  }

  void connect()
  return () => {
    cancelled = true
    if (controller) controller.abort()
    if (reconnectTimer) clearTimeout(reconnectTimer)
  }
}

/** Whether everything on screen that follows the board is being read now, or was a moment ago. */
function pageJustRead(client: QueryClient): boolean {
  const since = Date.now() - JUST_READ_MS
  const reads = boardFollowers().flatMap((queryKey) => client.getQueryCache().findAll({ queryKey, type: 'active' }))
  return reads.length > 0
    && reads.every(({ state }) => state.fetchStatus === 'fetching' || (state.dataUpdatedAt >= since && !state.isInvalidated))
}

/**
 * Subscribe the current view to real-time board events. After a pushed
 * `board_changed` the board react-query cache is invalidated, so the board
 * refetches once for all the changes of that moment — no interval polling.
 * Every named frame is also told to the page as a window event
 * (lib/live/route-frame.ts), and a reconnect as `automatos:stream-resumed`.
 *
 * The server opens each connection with a board_changed frame that names no
 * ticket, so the page catches up. The first one is skipped when the page has
 * only just made those reads; after a break it never is.
 *
 * @param enabled — gate the subscription (e.g. only while the board is mounted).
 */
export function useBoardEventStream(enabled: boolean = true): void {
  const queryClient = useQueryClient()
  const workspaceId = useWorkspaceOptional()?.workspace?.id
  // Keep a stable ref so the effect doesn't re-subscribe when the client ref
  // identity changes across renders.
  const queryClientRef = useRef(queryClient)
  queryClientRef.current = queryClient

  useEffect(() => {
    if (!enabled || typeof window === 'undefined') return

    const sinks: FrameSinks = {
      invalidateBoard: () => void queryClientRef.current.invalidateQueries({ queryKey: boardQueryKeys.all }),
      dispatch: (event) => window.dispatchEvent(event),
    }
    const isReading = () => queryClientRef.current.isFetching({ queryKey: boardQueryKeys.lists }) > 0
    const changes = gatherBoardChanges(sinks, isReading)
    let opening = true

    const onFrame = (frame: StreamFrame) => {
      if (frame.event !== BOARD_CHANGED_FRAME) {
        routeFrame(frame, sinks)
        return
      }
      const skipped = opening && ticketOf(frame) === null && pageJustRead(queryClientRef.current)
      opening = false
      if (!skipped) changes.add(frame)
    }
    const onResumed = () => {
      opening = false
      sinks.dispatch(new Event(STREAM_RESUMED_EVENT))
    }

    const close = keepStreamOpen({ onFrame, onResumed })
    return () => {
      close()
      changes.close()
    }
  }, [enabled, workspaceId])
}
