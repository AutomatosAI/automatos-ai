'use client'

/**
 * PRD-239 S6, PRD-245 S1.5 — two reads of a session agent's Model tab, moved from the Runtime section:
 * what the host says of a typed workspace folder (`GET /api/v1/cli-hosts/workspace-check`, debounced),
 * and the Automatos tools a ticket session may call (`GET /api/v1/cli-hosts/settings` → `session_tools`).
 *
 * Both routes answer 404 while session mode is off, so the tab mounts their users only while it is on.
 * Through the shared lazy `apiClient` import, as the other session reads are (`lazy-api-client.ts`).
 * Neither throws: a failed read is logged and shown as "could not check", or the tool line is left out.
 */
import { useEffect, useState } from 'react'

import { loadApiClient } from '@/components/agents/lazy-api-client'
import { normalizeSessionTools, type SessionTool, type WorkspaceCheck } from '@/components/agents/runtime-section'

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

/** The tools a session may call; [] until answered, on an older backend, and when the read fails. */
export function useSessionTools(): SessionTool[] {
  const [tools, setTools] = useState<SessionTool[]>([])
  useEffect(() => {
    let cancelled = false
    void (async () => {
      try {
        const apiClient = await loadApiClient()
        const settings = await apiClient.request<{ session_tools?: unknown }>(SESSION_SETTINGS_PATH)
        if (!cancelled) setTools(normalizeSessionTools(settings?.session_tools))
      } catch (error) {
        console.error('Could not read the tools a session may call:', error)
        if (!cancelled) setTools([])
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])
  return tools
}
