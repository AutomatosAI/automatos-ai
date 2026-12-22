'use client'

/**
 * PRD-300 §5.13 — the version a change was made from. A change held or opened from one version stays marked against
 * that version, even once someone saves a newer one: comparing it with the newer version would mark their edits as
 * the person's own. While that version is read (`GET /api/dashboards/{id}/versions/{version}`), and if it cannot be,
 * the version shown now stands in. `newer` says that someone saved since, so the page can say it at once: saving the
 * change is refused then (409), never stored over theirs.
 */
import { useDashboardVersion } from '@/hooks/use-dashboard-history'
import type { PageMessage } from '@/lib/dashboards/types'

export interface MadeFrom {
  /** Someone saved a newer version since the change was made. */
  readonly newer: boolean
  /** The document the change is marked against. */
  readonly document: PageMessage | null
}

/**
 * The version `version` of the dashboard as the change's base, given the version shown now (`shownVersion`, with its
 * `shownDocument`). A change made from the version shown now, or from no known version, is marked against it.
 */
export function useMadeFrom(
  dashboardId: string,
  version: string | null | undefined,
  shownVersion: string | null,
  shownDocument: PageMessage | null,
): MadeFrom {
  const newer = typeof version === 'string' && version !== '' && shownVersion !== null && version !== shownVersion
  const read = useDashboardVersion(dashboardId, newer ? version : '')
  return { newer, document: newer ? (read.data?.document ?? shownDocument) : shownDocument }
}
