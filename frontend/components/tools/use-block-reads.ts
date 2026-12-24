'use client'

/**
 * When a developer block reads its rows. A block keeps them in state of its own and the page stays open while the
 * person switches workspace, so the rows must follow: they are read once the workspace is known, and for each one
 * switched to the last one's go first.
 */
import { useCallback, useEffect, useRef } from 'react'

import { useWorkspace } from '@/hooks/use-workspace'

/** Reads the rows and keeps them; it drops an answer once `isShown` says its workspace is no longer the one on screen. */
export type BlockRead = (isShown: () => boolean) => Promise<void>

/**
 * Runs `read` when it is due, and again whenever `read` itself changes. `forget` empties the block of what belongs to
 * the last workspace. Returns the function that reads the rows again.
 */
export function useBlockReads(read: BlockRead, forget: () => void): () => Promise<void> {
  const { workspaceId, loading } = useWorkspace()
  const shownWorkspace = useRef(workspaceId)
  const latestForget = useRef(forget)
  latestForget.current = forget

  const refresh = useCallback(() => {
    const askedFor = shownWorkspace.current
    return read(() => shownWorkspace.current === askedFor)
  }, [read])

  useEffect(() => {
    if (loading) return
    if (shownWorkspace.current !== workspaceId) {
      shownWorkspace.current = workspaceId
      latestForget.current()
    }
    void refresh()
  }, [workspaceId, loading, refresh])

  return refresh
}
