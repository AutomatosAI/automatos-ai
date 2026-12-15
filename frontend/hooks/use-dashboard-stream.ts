'use client'

/**
 * PRD-308 §5.3 (D4) — Authenticated SSE stream for live telemetry dashboards.
 *
 * Uses `fetch` + `ReadableStream` with `await apiClient.getAuthHeaders()` (`Authorization`
 * and `X-Workspace-Id` — NEVER native `EventSource` or query-string JWTs).
 *
 * - Extracts `id:`, `event:`, and multi-line `data:` lines (with `\r\n` normalization).
 * - Sends `Last-Event-ID` on reconnect and refreshes auth headers on every attempt.
 * - Halts backoff immediately on HTTP `403`/`404` or `event: revoked`.
 * - Respects `Retry-After` on HTTP `429`.
 * - Signals `fallbackToPolling = true` after consecutive transport errors so callers
 *   degrade cleanly to `/api/dashboards/{id}/data` polling when proxies block SSE.
 */
import { useEffect, useRef, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import type { DataMessage } from '@/lib/dashboards/types'
import { isNonEmptyString, isRecord } from '@/lib/described-pages/guards'

const BASE_BACKOFF_MS = 1000
const MAX_BACKOFF_MS = 30_000
const FALLBACK_AFTER_FAILURES = 2

export interface DashboardSSEFrame {
  id: string | null
  event: string
  data: unknown
}

export interface DashboardStreamState {
  connected: boolean
  revoked: boolean
  fallbackToPolling: boolean
  latestMessage: DataMessage | null
  lastSeq: string | null
}

const INITIAL_STATE: DashboardStreamState = {
  connected: false,
  revoked: false,
  fallbackToPolling: false,
  latestMessage: null,
  lastSeq: null,
}

function parseSingleSSEBlock(raw: string): DashboardSSEFrame | null {
  if (!raw.trim()) return null
  let id: string | null = null
  let event = 'message'
  const dataLines: string[] = []
  for (const line of raw.split('\n')) {
    if (line.startsWith(':')) continue
    if (line.startsWith('id:')) id = line.slice(3).trim()
    else if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart())
  }
  if (dataLines.length === 0) return null
  const dataText = dataLines.join('\n')
  let parsed: unknown = dataText
  try {
    parsed = JSON.parse(dataText)
  } catch {
    // Keep raw text payload
  }
  return { id, event, data: parsed }
}

/** Parse complete SSE frames (`id:`, `event:`, `data:`) from a buffered stream chunk. */
export function parseDashboardSSEFrames(buffer: string): { frames: DashboardSSEFrame[]; rest: string } {
  const parts = buffer.replace(/\r\n/g, '\n').split('\n\n')
  const rest = parts.pop() ?? ''
  const frames: DashboardSSEFrame[] = []
  for (const raw of parts) {
    const frame = parseSingleSSEBlock(raw)
    if (frame) frames.push(frame)
  }
  return { frames, rest }
}

/** Strictly validate an incoming SSE `updateDataModel` payload so malformed frames never crash React. */
export function extractUpdateMessage(payload: unknown): DataMessage | null {
  if (!isRecord(payload)) return null
  const candidate = Array.isArray(payload.messages) && payload.messages.length > 0 ? payload.messages[0] : payload
  if (!isRecord(candidate) || candidate.version !== '1.0') return null
  const update = candidate.updateDataModel
  if (!isRecord(update) || !isNonEmptyString(update.surfaceId) || !isNonEmptyString(update.path)) return null
  if (update.path !== '/feeds' && !update.path.startsWith('/feeds/')) return null
  if (!isRecord(update.value)) return null
  return Object.freeze({
    version: '1.0',
    updateDataModel: Object.freeze({
      surfaceId: update.surfaceId,
      path: update.path,
      value: update.value,
    }),
  })
}

function retryAfterMs(response: Response): number | null {
  const raw = response.headers.get('Retry-After')
  if (!raw) return null
  const seconds = Number(raw)
  return Number.isFinite(seconds) && seconds >= 0 ? Math.min(MAX_BACKOFF_MS, Math.ceil(seconds * 1000)) : null
}

type StreamSession = {
  cancelled: boolean
  attempt: number
  lastEventId: string | null
  controller: AbortController | null
  reconnectTimer: ReturnType<typeof setTimeout> | null
  setState: React.Dispatch<React.SetStateAction<DashboardStreamState>>
  onUpdateRef: React.MutableRefObject<((message: DataMessage, seq: string | null) => void) | undefined>
}

async function openStreamResponse(
  dashboardId: string,
  lastEventId: string | null,
  signal: AbortSignal,
): Promise<Response> {
  const authHeaders = await apiClient.getAuthHeaders()
  const headers: Record<string, string> = { ...authHeaders, Accept: 'text/event-stream' }
  if (lastEventId) headers['Last-Event-ID'] = lastEventId
  const url = `${apiClient.getBaseUrl()}/api/dashboards/${encodeURIComponent(dashboardId)}/stream`
  return fetch(url, { method: 'GET', headers, signal })
}

function handleSSEFrame(frame: DashboardSSEFrame, session: StreamSession): 'revoked' | 'ok' {
  if (frame.id) session.lastEventId = frame.id
  if (frame.event === 'revoked') {
    session.setState((prev) => ({ ...prev, connected: false, revoked: true, fallbackToPolling: false }))
    return 'revoked'
  }
  if (frame.event !== 'updateDataModel') return 'ok'
  const msg = extractUpdateMessage(frame.data)
  if (!msg) return 'ok'
  session.setState((prev) => ({ ...prev, latestMessage: msg, lastSeq: frame.id ?? prev.lastSeq }))
  session.onUpdateRef.current?.(msg, frame.id)
  return 'ok'
}

async function drainSSEBody(body: ReadableStream<Uint8Array>, session: StreamSession): Promise<boolean> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (!session.cancelled) {
    const { done, value } = await reader.read()
    if (done) return false
    buffer += decoder.decode(value, { stream: true })
    const { frames, rest } = parseDashboardSSEFrames(buffer)
    buffer = rest
    for (const frame of frames) {
      if (handleSSEFrame(frame, session) === 'revoked') {
        await reader.cancel().catch(() => {})
        return true
      }
    }
  }
  return false
}

function scheduleStreamReconnect(dashboardId: string, session: StreamSession, overrideDelayMs?: number | null) {
  if (session.cancelled) return
  session.attempt += 1
  const fallback = session.attempt >= FALLBACK_AFTER_FAILURES
  session.setState((prev) => ({ ...prev, connected: false, fallbackToPolling: prev.fallbackToPolling || fallback }))
  const backoff = Math.min(BASE_BACKOFF_MS * 2 ** (session.attempt - 1), MAX_BACKOFF_MS)
  const delay = overrideDelayMs != null ? Math.max(backoff, overrideDelayMs) : backoff
  session.reconnectTimer = setTimeout(() => {
    void connectDashboardStream(dashboardId, session)
  }, delay)
}

async function connectDashboardStream(dashboardId: string, session: StreamSession): Promise<void> {
  if (session.cancelled) return
  session.controller = new AbortController()
  try {
    const response = await openStreamResponse(dashboardId, session.lastEventId, session.controller.signal)
    if (session.cancelled) return
    if (response.status === 403 || response.status === 404) {
      session.setState((prev) => ({ ...prev, connected: false, revoked: response.status === 403, fallbackToPolling: false }))
      return
    }
    if (!response.ok || !response.body) {
      scheduleStreamReconnect(dashboardId, session, response.status === 429 ? retryAfterMs(response) : null)
      return
    }
    session.attempt = 0
    session.setState((prev) => ({ ...prev, connected: true, fallbackToPolling: false }))
    const revoked = await drainSSEBody(response.body, session)
    if (!revoked && !session.cancelled) scheduleStreamReconnect(dashboardId, session)
  } catch (err) {
    if (session.cancelled || (err instanceof DOMException && err.name === 'AbortError')) return
    scheduleStreamReconnect(dashboardId, session)
  }
}

export function useDashboardStream(
  dashboardId: string,
  enabled: boolean,
  onUpdate?: (message: DataMessage, seq: string | null) => void,
  workspaceId?: string | null,
): DashboardStreamState {
  const [state, setState] = useState<DashboardStreamState>(INITIAL_STATE)
  const onUpdateRef = useRef(onUpdate)
  onUpdateRef.current = onUpdate

  useEffect(() => {
    setState(INITIAL_STATE)
    if (!enabled || !dashboardId) return
    const session: StreamSession = {
      cancelled: false,
      attempt: 0,
      lastEventId: null,
      controller: null,
      reconnectTimer: null,
      setState,
      onUpdateRef,
    }
    void connectDashboardStream(dashboardId, session)
    return () => {
      session.cancelled = true
      session.controller?.abort()
      if (session.reconnectTimer) clearTimeout(session.reconnectTimer)
    }
  }, [dashboardId, enabled, workspaceId])

  return state
}
