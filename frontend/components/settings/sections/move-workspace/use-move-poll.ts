'use client'

/**
 * PRD-273 US-273-08 — cancellable sequential polling hook for export/import jobs.
 *
 * Waits for each status fetch to settle before scheduling the next tick (preventing overlapping
 * requests), clears transient poll errors on recovery, and stops polling only on terminal HTTP errors
 * (401/403/404/410). Any other failure says nothing about the job, which runs on the server and which only its id
 * can find again: the id is kept and the read is made again, waiting longer after each failure in a row.
 */
import { useEffect, useRef } from 'react'

import { moveErrorStatus } from '@/lib/workspace-move/api'

const POLL_MS = 2000
const MAX_RETRY_MS = 30_000
const TERMINAL_STATUSES = new Set([401, 403, 404, 410])

export function moveJobStorageKey(kind: 'export' | 'import', workspaceId: string): string {
  return `automatos:workspace-move:${kind}:${workspaceId}`
}

function isTerminal(err: unknown): boolean {
  const status = moveErrorStatus(err)
  return status !== null && TERMINAL_STATUSES.has(status)
}

/** The wait before the next read, after this many failures in a row. */
function retryDelay(failures: number): number {
  return Math.min(POLL_MS * 2 ** (failures - 1), MAX_RETRY_MS)
}

function readStoredJobId(key: string): string | null {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage?.getItem(key) ?? null : null
  } catch {
    return null // Private mode: nothing was stored either.
  }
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

/** Reads the job a reload left behind, until it answers, the server says it is gone, or another job takes its place. */
export function useRestoreMoveJob<T>(
  storageKey: string,
  fetcher: (id: string) => Promise<T>,
  shouldKeep: (data: T) => boolean,
  onRestored: (data: T) => void,
  onRetrying: (err: unknown) => void,
): void {
  const callbacks = useRef({ fetcher, shouldKeep, onRestored, onRetrying })
  callbacks.current = { fetcher, shouldKeep, onRestored, onRetrying }

  useEffect(() => {
    const storedId = readStoredJobId(storageKey)
    if (!storedId) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | null = null
    let failures = 0
    // A job started while this one could not be read is stored in its place.
    const replaced = () => cancelled || readStoredJobId(storageKey) !== storedId

    const read = async () => {
      if (replaced()) return
      try {
        const data = await callbacks.current.fetcher(storedId)
        if (replaced()) return
        if (!callbacks.current.shouldKeep(data)) writeStoredJobId(storageKey, null)
        callbacks.current.onRestored(data)
      } catch (err) {
        if (replaced()) return
        if (isTerminal(err)) {
          writeStoredJobId(storageKey, null)
          return
        }
        failures += 1
        callbacks.current.onRetrying(err)
        timer = setTimeout(read, retryDelay(failures))
      }
    }

    void read()
    return () => {
      cancelled = true
      if (timer !== null) clearTimeout(timer)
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
        const terminal = isTerminal(err)
        callbacks.current.onError(err, terminal)
        if (!terminal) {
          timer = setTimeout(tick, retryDelay(failures))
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
