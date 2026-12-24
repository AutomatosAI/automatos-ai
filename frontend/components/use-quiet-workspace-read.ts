'use client'

import { useRef, type MutableRefObject } from 'react'

import type { Workspace } from './workspace-provider'

interface QuietReadOptions {
  /** The workspace on screen: the only one a quiet read asks for, and the only one it may change. */
  readonly shownId: string | null
  /** The provider's last full read or switch, and the last of them to have finished. */
  readonly startedRef: MutableRefObject<number>
  readonly settledRef: MutableRefObject<number>
  readonly read: (workspaceId: string) => Promise<Workspace | null>
  readonly apply: (next: Workspace) => void
}

/**
 * PRD-319 US-108: the workspace read again with no "loading" and no error, so the page never flickers.
 * It gives way to a full read or a switch: none starts while one is under way, and an answer that
 * arrives after one has started is dropped. Of two quiet reads, only the later one's answer counts.
 */
export function useQuietWorkspaceRead({ shownId, startedRef, settledRef, read, apply }: QuietReadOptions) {
  const latestRef = useRef(0)
  return async (): Promise<void> => {
    const started = startedRef.current
    if (!shownId || started !== settledRef.current) return
    const mine = ++latestRef.current
    try {
      const next = await read(shownId)
      if (next && mine === latestRef.current && started === startedRef.current) apply(next)
    } catch (err) {
      console.warn('Could not read the workspace again:', err)
    }
  }
}

/** `next` in place of `current`, when it is the same workspace and something in it changed. */
export function sameWorkspaceRead(current: Workspace | null, next: Workspace): Workspace | null {
  if (current?.id !== next.id) return current
  return JSON.stringify(current) === JSON.stringify(next) ? current : next
}
