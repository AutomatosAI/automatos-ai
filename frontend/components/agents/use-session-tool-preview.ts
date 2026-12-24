'use client'

/**
 * #942 — what this agent's sessions get, and what they would miss, for the selection on screen.
 *
 * The saved agent is the agent page's own read (`useSavedAgent`), which a save refreshes, so the boxes
 * show what was just saved. While the owner ticks boxes, or when a saved api agent is being switched to
 * cli (its detail carries no gaps), `GET /api/agents/{id}?groups=` asks the backend for the gaps of the
 * selection, debounced. Never throws: on a failed call the page keeps what it last knew, and an older
 * backend simply returns no groups.
 */

import { useEffect, useMemo, useState } from 'react'
import type { SessionToolGapEntry, SessionToolGroups } from '@/types/session-tools'
import { loadApiClient } from './lazy-api-client'
import { agentDetailPath, normalizeSessionToolGroups } from './session-tool-groups-model'
import { useSavedAgent, type SavedAgentRead } from './use-saved-agent'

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
const NOT_ASKED: SessionToolPreviewRead = { ...UNKNOWN, status: 'loading' }

export const PREVIEW_DEBOUNCE_MS = 400

/** What an agent's detail says of its session tools. */
interface AgentTools {
  readonly session_tool_groups?: unknown
  readonly session_tool_gaps?: unknown
}

function gapsOf(detail: AgentTools | null): SessionToolGapEntry[] | null {
  const gaps = detail?.session_tool_gaps
  return Array.isArray(gaps) ? (gaps as SessionToolGapEntry[]) : null
}

/** The gaps the saved agent would have with these groups on. */
async function readPreviewGaps(agentId: number, groups: string[]): Promise<SessionToolGapEntry[] | null> {
  const apiClient = await loadApiClient()
  return gapsOf(await apiClient.request<AgentTools>(agentDetailPath(agentId, groups)))
}

/** The selection to preview: the owner's edit, else the saved one when the saved agent reports no gaps; null = nothing to ask. */
function previewKey(draft: string[] | undefined, saved: SessionToolPreview): string | null {
  if (!saved.groups) return null
  if (draft) return draft.join(',')
  return saved.gaps === null ? saved.groups.enabled.join(',') : null
}

/** The gaps of the selection on screen, asked after a pause; null when there is nothing to ask. */
function usePreviewGaps(key: string | null, agentId: number): SessionToolGapEntry[] | null {
  const [previewGaps, setPreviewGaps] = useState<SessionToolGapEntry[] | null>(null)
  useEffect(() => {
    if (key === null) {
      setPreviewGaps(null)
      return
    }
    let cancelled = false
    const timer = setTimeout(() => {
      readPreviewGaps(agentId, key.split(',').filter(Boolean)).then(
        (gaps) => !cancelled && setPreviewGaps(gaps),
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

/** The saved agent's groups and gaps, as the page last read them. */
function savedToolsOf(read: SavedAgentRead): SessionToolPreview {
  if (read.status !== 'ready') return UNKNOWN
  const detail = read.detail as AgentTools | null
  return { groups: normalizeSessionToolGroups(detail?.session_tool_groups), gaps: gapsOf(detail) }
}

export function useSessionToolPreview(
  agentId: number,
  draft: string[] | undefined,
  enabled: boolean,
): SessionToolPreviewRead {
  const read = useSavedAgent(agentId)
  const saved = useMemo(() => savedToolsOf(read), [read])
  const previewGaps = usePreviewGaps(enabled ? previewKey(draft, saved) : null, agentId)
  return enabled ? { groups: saved.groups, gaps: previewGaps ?? saved.gaps, status: read.status } : NOT_ASKED
}
