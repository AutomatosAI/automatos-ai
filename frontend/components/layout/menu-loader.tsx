'use client'

/**
 * PRD-288 §9.4 — loads the menu core serves into the menu store (lib/menu/store.ts).
 *
 * Mounted once, inside WorkspaceProvider and the query client (components/providers.tsx). After
 * hydration it draws the menu kept on this device for the workspace (the current one, or before
 * that is known the one this browser last used), then asks the server (`GET /api/menu`,
 * hooks/use-menu.ts), draws the answer and keeps it for the next visit. A failed load with a kept
 * menu keeps the kept one; with nothing kept, the menus say so and offer "Try again", which asks
 * again (or, when the workspace itself did not load, reloads the workspace). It draws nothing.
 */
import { useEffect, useRef } from 'react'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useMenuQuery } from '@/hooks/use-menu'
import { keepMenu, readActiveWorkspaceId, readKeptMenu } from '@/lib/menu/keep'
import { markMenuFailed, resetMenu, setMenuRetry, showMenu } from '@/lib/menu/store'

const LOG_PREFIX = '[menu]'
const NOT_LOADED = 'The menu was not loaded'

/** Draws the kept menu for `workspaceId` (or the last used workspace), or nothing while none is kept. */
function useKeptMenu(workspaceId: string | null): void {
  useEffect(() => {
    const keptFor = workspaceId ?? readActiveWorkspaceId()
    const kept = keptFor === null ? null : readKeptMenu(keptFor)
    if (kept === null) resetMenu()
    else showMenu(kept)
  }, [workspaceId])
}

/** Points the menus' "Try again" at the latest way to ask again, while mounted. */
function useRetry(retry: () => void): void {
  const latest = useRef(retry)
  useEffect(() => {
    latest.current = retry
  })
  useEffect(() => {
    setMenuRetry(() => latest.current())
    return () => setMenuRetry(null)
  }, [])
}

/** Loads the served menu into the menu store; draws nothing. */
export function MenuLoader(): null {
  const context = useWorkspaceOptional()
  const workspaceId = context?.workspace?.id ?? null
  const workspaceFailed = workspaceId === null && Boolean(context?.error) && context?.isLoading === false
  const { data, error, refetch } = useMenuQuery(workspaceId)

  useKeptMenu(workspaceId)

  useEffect(() => {
    if (workspaceId === null || data === undefined) return
    keepMenu(workspaceId, data)
    showMenu(data)
  }, [workspaceId, data])

  useEffect(() => {
    if (!error && !workspaceFailed) return
    if (error) console.warn(LOG_PREFIX, NOT_LOADED, error)
    markMenuFailed()
  }, [error, workspaceFailed])

  useRetry(() => {
    if (workspaceId !== null) void refetch()
    else void context?.refreshWorkspace()
  })

  return null
}
