'use client'

import { useEffect, useState } from 'react'
import useLocalStorageState from 'use-local-storage-state'

import { useWorkspaceOptional } from '@/components/workspace-provider'

/** Where the folded choice is kept, per workspace (PRD-292 D15: one person, two workspaces, two pages). */
export const NUMBERS_FOLDED_KEY_PREFIX = 'automatos-command-center-numbers-folded.'

export function numbersFoldedKey(workspaceId: string): string {
  return `${NUMBERS_FOLDED_KEY_PREFIX}${workspaceId}`
}

/** Read while no workspace is known; never written, so nothing is kept without a workspace. */
const NO_WORKSPACE_KEY = `${NUMBERS_FOLDED_KEY_PREFIX}none`

export interface NumbersFold {
  readonly folded: boolean
  readonly setFolded: (next: boolean) => void
}

/**
 * PRD-292 §4.5 (US-201, D4, D15) — whether the Command Center's numbers are folded to one line. Folded until this
 * person opens them (PRD-315 4.9: 15 tiles stood before the work, on every section). The choice is kept in this browser under a key that names the workspace, as the agent list's fold is
 * (`use-local-storage-state`, which draws the default on the server and on hydration and reads the kept value after,
 * so the first paint never mismatches). With no workspace known the choice lasts as long as the page and is not kept.
 * A choice made while the workspace is still being read is that workspace's: it holds, and is kept once it is known.
 * No default is written: an unset key reads as folded, and whoever opened or folded them before keeps that.
 */
export function useNumbersFold(): NumbersFold {
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const [kept, setKept] = useLocalStorageState<boolean>(workspaceId ? numbersFoldedKey(workspaceId) : NO_WORKSPACE_KEY)
  const [unkept, setUnkept] = useState<boolean | null>(null)

  useEffect(() => {
    if (!workspaceId || unkept === null) return
    setKept(unkept)
    setUnkept(null)
  }, [workspaceId, unkept, setKept])

  if (!workspaceId) return { folded: unkept ?? true, setFolded: setUnkept }
  return { folded: unkept ?? kept !== false, setFolded: setKept }
}
