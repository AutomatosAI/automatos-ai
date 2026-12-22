'use client'

/**
 * PRD-293 §4.1, US-213 — what this install's edition offers, read once from the server (`GET /api/settings/edition`,
 * lib/settings/overview.ts), for every part of Settings that needs it: the person (use-settings-person.ts) and
 * the page's failed state. One query key, so the read is made once and shared.
 *
 * The edition does not change while the install runs, so the answer is kept for the page's life. A read that
 * failed is not retried on its own: the page shows the failed state with Retry and never a guess. The route asks
 * for a member of the open workspace, so nothing is asked until the workspace is known.
 */
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { getSettingsEdition } from '@/lib/settings/overview'
import type { SettingsEditionFacts } from '@/lib/settings/overview'

export const SETTINGS_EDITION_QUERY_KEY = ['settings', 'edition'] as const

export interface SettingsEditionRead {
  /** The facts, once read. */
  readonly facts: SettingsEditionFacts | undefined
  /** The read never answered and is not being tried again. */
  readonly failed: boolean
  /** Reads again. */
  readonly retry: () => void
}

export function useSettingsEdition(): SettingsEditionRead {
  const workspaceKnown = Boolean(useWorkspace().workspace?.id)
  const read = useQuery<SettingsEditionFacts>({
    queryKey: SETTINGS_EDITION_QUERY_KEY,
    queryFn: getSettingsEdition,
    enabled: workspaceKnown,
    staleTime: Infinity,
    retry: false,
  })
  return {
    facts: read.data,
    failed: read.data === undefined && read.isError && !read.isFetching,
    retry: () => { void read.refetch() },
  }
}
