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
import { useEffect, useRef, type MutableRefObject } from 'react'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useMenuQuery } from '@/hooks/use-menu'
import { keepMenu, readActiveWorkspaceId, readKeptMenu } from '@/lib/menu/keep'
import { getMenuState, markMenuFailed, resetMenu, setMenuRetry, showMenu } from '@/lib/menu/store'
import type { MenuDocument } from '@/lib/menu/types'

const LOG_PREFIX = '[menu]'
const NOT_LOADED = 'The menu was not loaded'

/** The workspace whose menu the store draws now: `undefined` before any, `null` when none is. */
type DrawnFor = MutableRefObject<string | null | undefined>

/** True when the store already draws a menu with this content (a re-read copy is a new object). */
function drawsSameMenu(kept: MenuDocument): boolean {
  const drawn = getMenuState().menu
  return drawn !== null && JSON.stringify(drawn) === JSON.stringify(kept)
}

/**
 * Draws the kept menu for `workspaceId` (or the last used workspace), or nothing while none is kept.
 * When the workspace becomes known and it is the one already drawn, nothing is redrawn and nothing is
 * emptied; a menu is never left drawn under another workspace.
 */
function useKeptMenu(workspaceId: string | null, drawnFor: DrawnFor): void {
  useEffect(() => {
    const keptFor = workspaceId ?? readActiveWorkspaceId()
    const kept = keptFor === null ? null : readKeptMenu(keptFor)
    if (kept === null) {
      if (drawnFor.current === keptFor && keptFor !== null) return
      resetMenu()
      drawnFor.current = null
      return
    }
    if (!drawsSameMenu(kept)) showMenu(kept)
    drawnFor.current = keptFor
  }, [workspaceId, drawnFor])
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

  const drawnFor: DrawnFor = useRef<string | null | undefined>(undefined)
  useKeptMenu(workspaceId, drawnFor)

  useEffect(() => {
    if (workspaceId === null || data === undefined) return
    keepMenu(workspaceId, data)
    showMenu(data)
    drawnFor.current = workspaceId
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
