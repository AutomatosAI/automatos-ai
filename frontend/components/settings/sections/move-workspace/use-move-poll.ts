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
