'use client'

/**
 * PRD-290 D19 — is session mode on for this install? The server says so: `GET /health`'s
 * `cli_runtime_enabled` (`orchestrator/main.py`, from `CLI_RUNTIME_ENABLED`), which a save of a session
 * agent also needs (`core/cli_runtime.py`). The page asks the server, not the edition's name: a local
 * install with session mode off must not offer a choice its own save refuses.
 *
 * Read through the one shared `/health` query (`hooks/use-backend-health.ts`), the same one Settings →
 * Session mode reads, so this adds no request of its own: it reads the cached answer, or asks once.
 * In the enterprise edition that query answers with no body (null), which reads as off, as the
 * edition is (`core/editions.py`).
 *
 * A read that failed on every retry is off: no session field is drawn and no session read is made. It
 * is reported as `failed`, so a screen can say it could not check rather than that the mode is off.
 * The last answer stands while a later ask fails, so one blip never takes the choice away.
 */
import { useEffect } from 'react'

import { useBackendHealthQuery } from '@/hooks/use-backend-health'

/** What this reads from `GET /health`. */
export interface SessionModeHealth {
  readonly cli_runtime_enabled?: boolean
}

export interface SessionModeState {
  /** true or false once the server has answered or the read failed; null while not yet known. */
  readonly on: boolean | null
  /** The read failed and nothing was answered before: `on` is false because nothing could be checked. */
  readonly failed: boolean
}

/** The parts of the query this reads. */
export interface SessionModeQuery {
  /** undefined until answered; null is an answer with no body (enterprise). */
  readonly data: SessionModeHealth | null | undefined
  readonly isError: boolean
}

/** Session mode from the `/health` query. Pure. */
export function sessionModeOf(query: SessionModeQuery): SessionModeState {
  if (query.data !== undefined) return { on: query.data?.cli_runtime_enabled === true, failed: false }
  if (query.isError) return { on: false, failed: true }
  return { on: null, failed: false }
}

/** Session mode, and whether the read failed. */
export function useSessionMode(): SessionModeState {
  const query = useBackendHealthQuery<SessionModeHealth>()
  const { error } = query
  useEffect(() => {
    if (error) console.error('Could not read whether session mode is on (GET /health):', error)
  }, [error])
  return sessionModeOf(query)
}

/** true while the server says session mode is on, false when off or unreadable, null while not yet known. */
export function useSessionModeOn(): boolean | null {
  return useSessionMode().on
}
