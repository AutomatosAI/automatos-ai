'use client'

/**
 * PRD-239 S6, PRD-245 S1.5 — two reads of a session agent's Model tab, moved from the Runtime section:
 * what the host says of a typed workspace folder (`GET /api/v1/cli-hosts/workspace-check`, debounced),
 * and the Automatos tools a ticket session may call (`GET /api/v1/cli-hosts/settings` → `session_tools`).
 *
 * Both routes answer 404 while session mode is off: the folder check's user is mounted only while it is on,
 * and the tools are read only while `enabled` (the Model tab passes "a session agent, session mode on").
 * Through the shared lazy `apiClient` import, as the other session reads are (`lazy-api-client.ts`).
 * Neither throws: a failed read is logged and shown as "could not check", or the tool line is left out.
 *
 * PRD-291 §4.9a: `useSessionToolReads` holds the session tool section's two reads in the Model tab, which
 * hands them to the section, so the tab knows whether its side has anything to draw. Moved, not copied: each
 * read is made once, by this hook, as the section made it before.
 */
import { useEffect, useState } from 'react'

import { loadApiClient } from '@/components/agents/lazy-api-client'
import { normalizeSessionTools, type SessionTool, type WorkspaceCheck } from '@/components/agents/runtime-section'
import { useSessionToolPreview, type SessionToolPreviewRead } from '@/components/agents/use-session-tool-preview'

export const WORKSPACE_CHECK_DEBOUNCE_MS = 400
export const WORKSPACE_CHECK_PATH = '/api/v1/cli-hosts/workspace-check'
export const SESSION_SETTINGS_PATH = '/api/v1/cli-hosts/settings'

export interface WorkspaceCheckRead {
  /** The last answer; kept while a newer path is being asked about. */
  readonly check: WorkspaceCheck | null
  /** The last ask failed. Neither an answer nor a failure: still checking. */
  readonly failed: boolean
}

const NOT_ASKED: WorkspaceCheckRead = { check: null, failed: false }

async function askWorkspaceCheck(path: string): Promise<WorkspaceCheck> {
  const apiClient = await loadApiClient()
  return apiClient.request<WorkspaceCheck>(`${WORKSPACE_CHECK_PATH}?path=${encodeURIComponent(path)}`)
}

/** What the host says of a typed working directory; nothing is asked for a blank one. */
export function useWorkspaceCheck(path: string): WorkspaceCheckRead {
  const [read, setRead] = useState<WorkspaceCheckRead>(NOT_ASKED)
  const trimmed = path.trim()
  useEffect(() => {
    if (!trimmed) {
      setRead(NOT_ASKED)
      return
    }
    let cancelled = false
    setRead((prev) => ({ ...prev, failed: false }))
    const timer = setTimeout(() => {
      askWorkspaceCheck(trimmed).then(
        (check) => !cancelled && setRead({ check, failed: false }),
        (error: unknown) => {
          console.error('Could not check the workspace folder:', error)
          if (!cancelled) setRead({ check: null, failed: true })
        },
      )
    }, WORKSPACE_CHECK_DEBOUNCE_MS)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [trimmed])
  return read
}

export interface SessionToolsRead {
  /** The tools a session may call; [] until answered, on an older backend, and when the read fails. */
  readonly tools: SessionTool[]
  /** The read answered or failed. */
  readonly loaded: boolean
}

const TOOLS_NOT_READ: SessionToolsRead = { tools: [], loaded: false }

async function readSessionTools(): Promise<SessionTool[]> {
  try {
    const apiClient = await loadApiClient()
    const settings = await apiClient.request<{ session_tools?: unknown }>(SESSION_SETTINGS_PATH)
    return normalizeSessionTools(settings?.session_tools)
  } catch (error) {
    console.error('Could not read the tools a session may call:', error)
    return []
  }
}

/** The tools a session may call, read while `enabled` (a session agent while session mode is on). */
export function useSessionTools(enabled: boolean): SessionToolsRead {
  const [read, setRead] = useState<SessionToolsRead>(TOOLS_NOT_READ)
  useEffect(() => {
    if (!enabled) {
      // The same constant, so React bails out when nothing changed; enabled again, the first render is not-read.
      setRead(TOOLS_NOT_READ)
      return
    }
    let cancelled = false
    setRead(TOOLS_NOT_READ)
    void readSessionTools().then((tools) => !cancelled && setRead({ tools, loaded: true }))
    return () => {
      cancelled = true
    }
  }, [enabled])
  return enabled ? read : TOOLS_NOT_READ
}

/** The session tool section's reads, made by the Model tab so it knows whether the side has anything to draw. */
export interface SessionToolReads {
  readonly preview: SessionToolPreviewRead
  readonly sessionTools: SessionToolsRead
}

/**
 * PRD-291 §4.9a — the two reads behind a session agent's tools (the saved agent's groups and gaps, and the
 * tools a session may call), held by the Model tab and handed to the section, so the tab can tell loading,
 * failed, something to draw and nothing to draw. Each is made once, only while `enabled`.
 */
export function useSessionToolReads(agentId: number, draftGroups: string[] | undefined, enabled: boolean): SessionToolReads {
  const preview = useSessionToolPreview(agentId, draftGroups, enabled)
  const sessionTools = useSessionTools(enabled)
  return { preview, sessionTools }
}
