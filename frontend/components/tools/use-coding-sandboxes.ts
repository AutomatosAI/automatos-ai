'use client'

/**
 * PRD-296 Wave 4 — the state of Coding sandboxes on `/tools`: the install's readiness, the workspace's sessions with
 * their Destroy, and the recent branch checks. Moved out of coding-sandboxes-section.tsx (PRD-315 4.3), so the page
 * knows whether the block is shown and what it holds while it is closed.
 */
import { useCallback, useEffect, useRef, useState } from 'react'

import { apiClient } from '@/lib/api-client'
import { isSandboxStatus } from './sandbox-types'
import type { SandboxStatusView } from './sandbox-types'

/** The answer, or null when there is none to draw: the route refuses who may not manage the workspace, and an
 * install without sandboxes has no such route. The block then hides, which is what it says. */
async function readStatus(withInactive: boolean): Promise<SandboxStatusView | null> {
  try {
    const answer = await apiClient.get<unknown>(`/api/sandboxes/status?include_inactive=${withInactive ? 'true' : 'false'}`)
    return isSandboxStatus(answer) ? answer : null
  } catch {
    return null
  }
}

async function destroySession(sessionId: string): Promise<string> {
  try {
    await apiClient.delete(`/api/sandboxes/${encodeURIComponent(sessionId)}`)
    return `Destroyed sandbox session ${sessionId.slice(0, 8)} and revoked its Git Proxy grants.`
  } catch (err: unknown) {
    return err instanceof Error ? err.message : 'Failed to destroy sandbox session.'
  }
}

export function useCodingSandboxes() {
  const [status, setStatus] = useState<SandboxStatusView | null>(null)
  /** The first read has come back, with a block to draw or without one. */
  const [settled, setSettled] = useState(false)
  const [includeInactive, setIncludeInactive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [destroyingId, setDestroyingId] = useState<string | null>(null)
  const [confirmingId, setConfirmingId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const reqSeq = useRef(0)

  const read = useCallback(async (withInactive: boolean, keepExistingOnError = false) => {
    const seq = ++reqSeq.current
    setLoading(true)
    const answer = await readStatus(withInactive)
    if (seq !== reqSeq.current) return
    if (answer !== null || !keepExistingOnError) setStatus(answer)
    setLoading(false)
    setSettled(true)
  }, [])

  useEffect(() => {
    void read(includeInactive)
  }, [includeInactive, read])

  const handleDestroy = async (sessionId: string) => {
    setDestroyingId(sessionId)
    setConfirmingId(null)
    setNotice(null)
    setNotice(await destroySession(sessionId))
    setDestroyingId(null)
    await read(includeInactive, true)
  }

  return {
    status, settled, includeInactive, setIncludeInactive, loading, destroyingId, confirmingId, setConfirmingId, notice,
    refresh: () => read(includeInactive, true), handleDestroy,
  }
}

export type CodingSandboxesState = ReturnType<typeof useCodingSandboxes>
