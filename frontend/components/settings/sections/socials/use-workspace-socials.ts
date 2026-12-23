'use client'

/**
 * PRD-293 US-408 — the workspace's part of Settings → Socials: what `GET /api/workspaces/current` says about
 * Socials (`available`: the install has it on; `enabled`: this workspace's own switch), and the switch's save,
 * `PUT /api/workspaces/current/socials` (an owner's or admin's, `workspace:manage`).
 *
 * The section's first read is the workspace's: while it is out the section shows its loading shape, and when it
 * failed the failed card with Retry, never a switch that says "Off" because nothing was read. After a save the
 * workspace is read again, so every gate (the Socials tab, Auto's tools, the marketplace package) follows.
 */
import { useCallback } from 'react'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { FAILED_DETAIL } from './copy'

export interface WorkspaceSocials {
  readonly read: SectionRead
  /** The install has Socials on, so the workspace may choose. */
  readonly available: boolean
  /** Socials is on for this workspace: the install's switch and its own. */
  readonly enabled: boolean
  /** Saves the workspace's switch; rejects when the server refused it. */
  save(next: boolean): Promise<void>
}

export function useWorkspaceSocials(): WorkspaceSocials {
  const { workspace, isLoading, error, refreshWorkspace } = useWorkspace()
  const read = sectionReadOf(
    [{ data: workspace ?? undefined, isError: error !== null, isFetching: isLoading, refetch: refreshWorkspace }],
    FAILED_DETAIL,
  )
  const available = workspace?.socials?.available ?? false
  const enabled = available && (workspace?.socials?.enabled ?? false)
  const save = useCallback(async (next: boolean) => {
    await apiClient.setWorkspaceSocialsEnabled(next)
    await refreshWorkspace()
  }, [refreshWorkspace])
  return { read, available, enabled, save }
}
