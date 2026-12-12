'use client'

/**
 * PRD-273 US-273-08 — cancellable sequential polling hook for export/import jobs.
 *
 * Waits for each status fetch to settle before scheduling the next tick (preventing overlapping
 * requests), clears transient poll errors on recovery, and stops polling on terminal HTTP errors
 * (401/403/404/410) or after MAX_CONSECUTIVE_ERRORS consecutive failures.
 */
import { useEffect, useRef } from 'react'

import { moveErrorStatus } from '@/lib/workspace-move/api'

const POLL_MS = 2000
const MAX_CONSECUTIVE_ERRORS = 3
const TERMINAL_STATUSES = new Set([401, 403, 404, 410])

export function moveJobStorageKey(kind: 'export' | 'import', workspaceId: string): string {
  return `automatos:workspace-move:${kind}:${workspaceId}`
}

export function writeStoredJobId(key: string, jobId: string | null): void {
  try {
    if (typeof window === 'undefined' || !window.sessionStorage) return
    if (jobId) window.sessionStorage.setItem(key, jobId)
    else window.sessionStorage.removeItem(key)
  } catch {
    // Ignore storage quota or private-mode errors.
  }
}

export function useRestoreMoveJob<T>(
  storageKey: string,
  fetcher: (id: string) => Promise<T>,
  shouldKeep: (data: T) => boolean,
  onRestored: (data: T) => void,
): void {
  const callbacks = useRef({ fetcher, shouldKeep, onRestored })
  callbacks.current = { fetcher, shouldKeep, onRestored }

  useEffect(() => {
    let storedId: string | null = null
    try {
      storedId = typeof window !== 'undefined' ? window.sessionStorage?.getItem(storageKey) ?? null : null
    } catch {
      return
    }
    if (!storedId) return
    let cancelled = false
    callbacks.current
      .fetcher(storedId)
      .then((data) => {
        if (cancelled) return
        if (!callbacks.current.shouldKeep(data)) writeStoredJobId(storageKey, null)
        callbacks.current.onRestored(data)
      })
      .catch(() => {
        if (!cancelled) writeStoredJobId(storageKey, null)
      })
    return () => {
      cancelled = true
    }
  }, [storageKey])
}

export function useMoveJobPoll<T>(
  jobId: string | null,
  active: boolean,
  fetcher: (id: string) => Promise<T>,
  onUpdate: (data: T) => void,
  onError: (err: unknown, stopped: boolean) => void,
): void {
  const callbacks = useRef({ fetcher, onUpdate, onError })
  callbacks.current = { fetcher, onUpdate, onError }

  useEffect(() => {
    if (!jobId || !active) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    let failures = 0

    const tick = async () => {
      try {
        const next = await callbacks.current.fetcher(jobId)
        if (cancelled) return
        failures = 0
        callbacks.current.onUpdate(next)
        timer = setTimeout(tick, POLL_MS)
      } catch (err) {
        if (cancelled) return
        failures += 1
        const status = moveErrorStatus(err)
        const terminal = (status !== null && TERMINAL_STATUSES.has(status)) || failures >= MAX_CONSECUTIVE_ERRORS
        callbacks.current.onError(err, terminal)
        if (!terminal) {
          timer = setTimeout(tick, POLL_MS)
        }
      }
    }

    timer = setTimeout(tick, POLL_MS)
    return () => {
      cancelled = true
      if (timer !== null) clearTimeout(timer)
    }
  }, [jobId, active])
}
