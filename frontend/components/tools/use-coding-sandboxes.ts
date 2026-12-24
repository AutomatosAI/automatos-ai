'use client'

/**
 * PRD-296 Wave 4 — the state of Coding sandboxes on `/tools`: the install's readiness, the workspace's sessions with
 * their Destroy, and the recent branch checks. Moved out of coding-sandboxes-section.tsx (PRD-315 4.3), so the page
 * knows whether the block is shown and what it holds while it is closed.
 */
import { useCallback, useRef, useState } from 'react'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { isHiddenStatus, LOAD_FAILED_LINE } from './developer-parts'
import { isSandboxStatus } from './sandbox-types'
import type { SandboxStatusView } from './sandbox-types'
import { useBlockReads } from './use-block-reads'

type SandboxReadResult =
  | { readonly kind: 'ok'; readonly status: SandboxStatusView }
  | { readonly kind: 'hidden' }
  | { readonly kind: 'error' }

/** The answer, hidden on 403/404 (not installed or not allowed), or error on 500/network. */
async function readStatus(withInactive: boolean): Promise<SandboxReadResult> {
  try {
    const answer = await apiClient.get<unknown>(`/api/sandboxes/status?include_inactive=${withInactive ? 'true' : 'false'}`)
    return isSandboxStatus(answer) ? { kind: 'ok', status: answer } : { kind: 'hidden' }
  } catch (err) {
    return isHiddenStatus(err) ? { kind: 'hidden' } : { kind: 'error' }
  }
}

async function destroySession(sessionId: string): Promise<string> {
  await apiClient.delete(`/api/sandboxes/${encodeURIComponent(sessionId)}`)
  return `Destroyed sandbox session ${sessionId.slice(0, 8)} and revoked its Git Proxy grants.`
}

export function useCodingSandboxes() {
  const [status, setStatus] = useState<SandboxStatusView | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  /** The first read has come back, with a block to draw or without one. */
  const [settled, setSettled] = useState(false)
  const [includeInactive, setIncludeInactive] = useState(false)
  const [loading, setLoading] = useState(false)
  /** The session whose Destroy waits for a yes. */
  const [confirmingId, setConfirmingId] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const reqSeq = useRef(0)

  const read = useCallback(async (withInactive: boolean, keepExistingOnError = false) => {
    const seq = ++reqSeq.current
    setLoading(true)
    const result = await readStatus(withInactive)
    if (seq !== reqSeq.current) return
    if (result.kind === 'ok') {
      setStatus(result.status)
      setLoadError(null)
    } else if (result.kind === 'hidden') {
      if (!keepExistingOnError) setStatus(null)
      setLoadError(null)
    } else {
      if (!keepExistingOnError) setStatus(null)
      setLoadError(LOAD_FAILED_LINE)
    }
    setLoading(false)
    setSettled(true)
  }, [])

  // A late answer is dropped by its number: each read, one for another workspace included, takes the next.
  const readShown = useCallback(() => read(includeInactive), [includeInactive, read])
  useBlockReads(readShown, () => {
    setStatus(null); setLoadError(null); setSettled(false)
    setConfirmingId(null); setNotice(null)
  })

  /** Rejects when it was refused, after saying so in a toast: the question that asked lies over the notice. */
  const handleDestroy = async (sessionId: string) => {
    setNotice(null)
    try {
      setNotice(await destroySession(sessionId))
    } catch (err: unknown) {
      toast.error(err instanceof Error ? err.message : 'Failed to destroy sandbox session.')
      throw err
    } finally {
      await read(includeInactive, true)
    }
  }

  return {
    status, loadError, settled, includeInactive, setIncludeInactive, loading, confirmingId, setConfirmingId, notice,
    refresh: () => read(includeInactive, true), handleDestroy,
  }
}

export type CodingSandboxesState = ReturnType<typeof useCodingSandboxes>
