'use client'

/**
 * PRD-292 §4.7 (US-203, D7) — the Command Center's Refresh, in both styles. Every number on the page is a react-query
 * read, so Refresh invalidates them all: the reads on screen refetch at once, the rest are marked stale and refetch
 * when next shown. (It used to call `router.refresh()`, which re-renders the server's parts and refetched none of
 * the page's numbers; Classic's button did nothing.)
 *
 * The press is "working" until every refetch it started has finished: `invalidateQueries` resolves then. The page's
 * own polls (every 60 s) are not the press, so a poll never spins the button. When the refetches end, the button
 * says when: "Updated 14:05".
 */
import { useCallback, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { format } from 'date-fns'

/** The clock the "Updated" line shows (date-fns pattern). */
const UPDATED_CLOCK = 'HH:mm'

export interface PageRefresh {
  /** Refetches every read the page shows. */
  readonly refresh: () => Promise<void>
  /** True from the press until its refetches have finished. */
  readonly refreshing: boolean
  /** "Updated <time>" once a press has finished, else null. */
  readonly updated: string | null
}

/** The line under a finished refresh: "Updated 14:05". */
export function updatedLabel(at: Date): string {
  return `Updated ${format(at, UPDATED_CLOCK)}`
}

/** Refresh for the Command Center page (Studio's shell and Classic's page). */
export function usePageRefresh(): PageRefresh {
  const queryClient = useQueryClient()
  const [refreshing, setRefreshing] = useState(false)
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null)

  const refresh = useCallback(async () => {
    setRefreshing(true)
    try {
      await queryClient.invalidateQueries()
      setUpdatedAt(new Date())
    } catch {
      // A read that fails shows its own failed state (a muted dash); Refresh only stops spinning.
    } finally {
      setRefreshing(false)
    }
  }, [queryClient])

  return { refresh, refreshing, updated: updatedAt ? updatedLabel(updatedAt) : null }
}
