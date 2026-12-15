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
 * - Signals `fallbackToPolling = true` after consecutive transport errors so callers
 *   degrade cleanly to `/api/dashboards/{id}/data` polling when proxies block SSE.
 */
import { useEffect, useRef, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import type { DataMessage } from '@/lib/dashboards/types'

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

/** Parse complete SSE frames (`id:`, `event:`, `data:`) from a buffered stream chunk. */
export function parseDashboardSSEFrames(buffer: string): { frames: DashboardSSEFrame[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, '\n')
  const parts = normalized.split('\n\n')
  const rest = parts.pop() ?? ''
  const frames: DashboardSSEFrame[] = []

  for (const raw of parts) {
    const trimmed = raw.trim()
    if (!trimmed || trimmed.startsWith(':')) continue

    let id: string | null = null
    let event = 'message'
    const dataLines: string[] = []

    for (const line of raw.split('\n')) {
      if (line.startsWith(':')) continue
      if (line.startsWith('id:')) {
        id = line.slice(3).trim()
      } else if (line.startsWith('event:')) {
        event = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart())
      }
    }

    if (dataLines.length === 0) continue
    const dataText = dataLines.join('\n')
    let parsed: unknown = dataText
    try {
      parsed = JSON.parse(dataText)
    } catch {
      // Keep raw text payload
    }
    frames.push({ id, event, data: parsed })
  }

  return { frames, rest }
}

function extractUpdateMessage(payload: unknown): DataMessage | null {
  if (!payload || typeof payload !== 'object') return null
  const record = payload as Record<string, unknown>
  if (Array.isArray(record.messages) && record.messages.length > 0) {
    const first = record.messages[0]
    if (first && typeof first === 'object' && 'updateDataModel' in first) {
      return first as DataMessage
    }
  }
  if ('updateDataModel' in record) {
    return record as unknown as DataMessage
  }
  return null
}

export function useDashboardStream(
  dashboardId: string,
  enabled: boolean,
  onUpdate?: (message: DataMessage, seq: string | null) => void,
): DashboardStreamState {
  const [state, setState] = useState<DashboardStreamState>({
    connected: false,
    revoked: false,
    fallbackToPolling: false,
    latestMessage: null,
    lastSeq: null,
  })
  const onUpdateRef = useRef(onUpdate)
  onUpdateRef.current = onUpdate

  useEffect(() => {
    if (!enabled || !dashboardId) {
      setState((prev) => (prev.connected ? { ...prev, connected: false } : prev))
      return
    }

    let cancelled = false
    let attempt = 0
    let lastEventId: string | null = null
    let controller: AbortController | null = null
    let reconnectTimer: ReturnType<typeof setTimeout> | null = null

    const scheduleReconnect = () => {
      if (cancelled) return
      attempt += 1
      const fallback = attempt >= FALLBACK_AFTER_FAILURES
      setState((prev) => ({ ...prev, connected: false, fallbackToPolling: prev.fallbackToPolling || fallback }))
      const delay = Math.min(BASE_BACKOFF_MS * 2 ** (attempt - 1), MAX_BACKOFF_MS)
      reconnectTimer = setTimeout(() => {
        void connect()
      }, delay)
    }

    const connect = async () => {
      if (cancelled) return
      controller = new AbortController()
      try {
        const authHeaders = await apiClient.getAuthHeaders()
        if (cancelled) return
        const headers: Record<string, string> = {
          ...authHeaders,
          Accept: 'text/event-stream',
        }
        if (lastEventId) {
          headers['Last-Event-ID'] = lastEventId
        }
        const url = `${apiClient.getBaseUrl()}/api/dashboards/${encodeURIComponent(dashboardId)}/stream`
        const response = await fetch(url, {
          method: 'GET',
          headers,
          signal: controller.signal,
        })

        if (response.status === 403 || response.status === 404) {
          setState((prev) => ({ ...prev, connected: false, revoked: response.status === 403, fallbackToPolling: false }))
          return
        }
        if (!response.ok || !response.body) {
          scheduleReconnect()
          return
        }

        attempt = 0
        setState((prev) => ({ ...prev, connected: true, fallbackToPolling: false }))

        const reader = response.body.getReader()
        const decoder = new TextDecoder()
        let buffer = ''

        while (!cancelled) {
          const { done, value } = await reader.read()
          if (done) break
          buffer += decoder.decode(value, { stream: true })
          const { frames, rest } = parseDashboardSSEFrames(buffer)
          buffer = rest

          for (const frame of frames) {
            if (frame.id) lastEventId = frame.id
            if (frame.event === 'revoked') {
              setState((prev) => ({ ...prev, connected: false, revoked: true, fallbackToPolling: false }))
              await reader.cancel().catch(() => {})
              return
            }
            if (frame.event === 'updateDataModel') {
              const msg = extractUpdateMessage(frame.data)
              if (msg) {
                setState((prev) => ({
                  ...prev,
                  latestMessage: msg,
                  lastSeq: frame.id ?? prev.lastSeq,
                }))
                onUpdateRef.current?.(msg, frame.id)
              }
            }
          }
        }
        if (!cancelled) scheduleReconnect()
      } catch (err) {
        if (cancelled) return
        if (err instanceof DOMException && err.name === 'AbortError') return
        scheduleReconnect()
      }
    }

    void connect()

    return () => {
      cancelled = true
      controller?.abort()
      if (reconnectTimer) clearTimeout(reconnectTimer)
    }
  }, [dashboardId, enabled])

  return state
}
