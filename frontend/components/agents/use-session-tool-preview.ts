'use client'

/**
 * #942 — what this agent's sessions get, and what they would miss, for the selection on screen.
 *
 * The saved agent is read once (`GET /api/agents/{id}`). While the owner ticks boxes, or when a
 * saved api agent is being switched to cli (its detail carries no gaps), the same call with
 * `?groups=` asks the backend for the gaps of the selection, debounced. Never throws: on a failed
 * call the page keeps what it last knew, and an older backend simply returns no groups.
 */

import { useEffect, useState } from 'react'
import type { SessionToolGapEntry, SessionToolGroups } from '@/types/session-tools'
import { loadApiClient } from './lazy-api-client'
import { agentDetailPath, normalizeSessionToolGroups } from './session-tool-groups-model'

export interface SessionToolPreview {
  /** the saved agent's groups; null on a backend older than #942 */
  groups: SessionToolGroups | null
  /** the gaps of the selection on screen, else of the saved agent; null when unknown */
  gaps: SessionToolGapEntry[] | null
}

/**
 * Where the read of the saved agent stands: `loading` until it answers (and while not asked: the hook is not
 * enabled), `ready` once it answered (an older backend answers with no groups), `failed` when the call failed.
 * PRD-291 §4.9a: the Model tab reads it so its side column is never an empty box.
 */
export type SessionToolPreviewStatus = 'loading' | 'ready' | 'failed'

export interface SessionToolPreviewRead extends SessionToolPreview {
  readonly status: SessionToolPreviewStatus
}

const UNKNOWN: SessionToolPreview = { groups: null, gaps: null }

export const PREVIEW_DEBOUNCE_MS = 400

async function readAgentTools(path: string): Promise<SessionToolPreview> {
  const apiClient = await loadApiClient()
  const detail = await apiClient.request<{ session_tool_groups?: unknown; session_tool_gaps?: unknown }>(path)
  const gaps = detail?.session_tool_gaps
  return {
    groups: normalizeSessionToolGroups(detail?.session_tool_groups),
    gaps: Array.isArray(gaps) ? (gaps as SessionToolGapEntry[]) : null,
  }
}

/** The selection to preview: the owner's edit, else the saved one when the saved agent reports no gaps; null = nothing to ask. */
function previewKey(draft: string[] | undefined, saved: SessionToolPreview): string | null {
  if (!saved.groups) return null
  if (draft) return draft.join(',')
  return saved.gaps === null ? saved.groups.enabled.join(',') : null
}

/** The gaps of the selection on screen, asked after a pause; null when there is nothing to ask. */
function usePreviewGaps(key: string | null, agentId: number | null): SessionToolGapEntry[] | null {
  const [previewGaps, setPreviewGaps] = useState<SessionToolGapEntry[] | null>(null)
  useEffect(() => {
    if (key === null || agentId === null) {
      setPreviewGaps(null)
      return
    }
    let cancelled = false
    const timer = setTimeout(() => {
      readAgentTools(agentDetailPath(agentId, key.split(',').filter(Boolean))).then(
        (view) => !cancelled && setPreviewGaps(view.gaps),
        () => undefined, // keep the last answer; the saved agent's gaps still show
      )
    }, PREVIEW_DEBOUNCE_MS)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [key, agentId])
  return previewGaps
}

export function useSessionToolPreview(
  agentId: number | null,
  draft: string[] | undefined,
  enabled: boolean,
): SessionToolPreviewRead {
  const [saved, setSaved] = useState<SessionToolPreview>(UNKNOWN)
  const [status, setStatus] = useState<SessionToolPreviewStatus>('loading')
  const active = enabled && agentId !== null

  useEffect(() => {
    if (!active || agentId === null) {
      // Back to the first state (the same constants, so React bails out when nothing changed): when this is
      // enabled again, the first render must not return the previous answer.
      setSaved(UNKNOWN)
      setStatus('loading')
      return
    }
    let cancelled = false
    const settle = (view: SessionToolPreview, next: SessionToolPreviewStatus) => {
      setSaved(view)
      setStatus(next)
    }
    setStatus('loading')
    readAgentTools(agentDetailPath(agentId, null)).then(
      (view) => !cancelled && settle(view, 'ready'),
      () => !cancelled && settle(UNKNOWN, 'failed'),
    )
    return () => {
      cancelled = true
    }
  }, [active, agentId])

  const previewGaps = usePreviewGaps(active ? previewKey(draft, saved) : null, agentId)

  return active ? { groups: saved.groups, gaps: previewGaps ?? saved.gaps, status } : { ...UNKNOWN, status: 'loading' }
}
