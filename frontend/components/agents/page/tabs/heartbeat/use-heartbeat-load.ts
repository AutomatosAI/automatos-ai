'use client'

/**
 * PRD-291 §4.3 — the Heartbeat tab's reads: the config (`/config`), the last result (`/last`). Only the config decides whether
 * the tab can edit: if it fails the tab shows no fields and registers no part. The last result is read again when the tab is opened again
 * (no polling runs while it is hidden) and after a run, so what is shown is always the stored result.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import { heartbeatConfigOf, heartbeatResultOf } from './heartbeat-model'
import type { HeartbeatConfig, HeartbeatResult } from './heartbeat-model'

export type HeartbeatLoad =
  | { readonly state: 'loading' }
  | { readonly state: 'failed' }
  | { readonly state: 'ready'; readonly config: HeartbeatConfig }

export interface HeartbeatReads {
  readonly load: HeartbeatLoad
  readonly last: HeartbeatResult | null
  retry(): void
  readLastAgain(): void
}

const base = (agentId: number) => `/api/heartbeat/agents/${agentId}`

async function readLast(agentId: number): Promise<HeartbeatResult | null> {
  try {
    return heartbeatResultOf(await apiClient.get<unknown>(`${base(agentId)}/last`))
  } catch (error) {
    console.error('Heartbeat last result did not load:', error)
    return null
  }
}

export function useHeartbeatReads(agentId: number, active: boolean): HeartbeatReads {
  const [load, setLoad] = useState<HeartbeatLoad>({ state: 'loading' })
  const [last, setLast] = useState<HeartbeatResult | null>(null)
  const [attempt, setAttempt] = useState(0)
  const [runs, setRuns] = useState(0)
  const opened = useRef(false)

  useEffect(() => {
    let live = true
    setLoad({ state: 'loading' })
    apiClient.get<unknown>(`${base(agentId)}/config`)
      .then((read) => { if (live) setLoad({ state: 'ready', config: heartbeatConfigOf(read) }) })
      .catch((error: unknown) => {
        console.error('Heartbeat config did not load:', error)
        if (live) setLoad({ state: 'failed' })
      })
    void readLast(agentId).then((result) => { if (live) setLast(result) })
    return () => { live = false }
  }, [agentId, attempt])

  useEffect(() => {
    if (!active) return
    if (!opened.current) { opened.current = true; return }
    let live = true
    void readLast(agentId).then((result) => { if (live && result) setLast(result) })
    return () => { live = false }
  }, [active, agentId, runs])

  const retry = useCallback(() => setAttempt((n) => n + 1), [])
  const readLastAgain = useCallback(() => setRuns((n) => n + 1), [])
  return { load, last, retry, readLastAgain }
}
