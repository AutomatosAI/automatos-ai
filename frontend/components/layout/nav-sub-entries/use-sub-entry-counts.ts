'use client'

/**
 * PRD-292 §4.4 (US-106) — the counts beside Command Centre's sub-entries, from the same hooks the
 * page reads, so a number in the menu and on the page share one cached response and cannot differ:
 * `useNeedsYou()` for Summary, `useWatches()` (live watches, `.total`) for Watchlist, and the open
 * questions (`useQuestions()`) for Questions.
 *
 * The questions read is passed in, not read here: the list is refused to a workspace role that
 * cannot answer (a viewer gets a 403), so only a component that has checked the role reads it
 * (sub-entry-counts.tsx). Without it, Questions has no count.
 *
 * Cost: every call adds an observer to those reads, each polling at its own interval (60 s for
 * Needs you and watches, 30 s for the questions). So this runs only inside the menu's list of
 * Command Centre's sub-entries while that list is shown (sub-entry-counts.tsx), never on every page.
 */
import { useMemo } from 'react'

import { useNeedsYou } from '@/hooks/use-needs-you'
import { useWatches } from '@/hooks/use-watches-api'
import type { ApprovalGrantsResponse } from '@/lib/api-client'
import { countOf, subEntryCounts, type CountRead, type SubEntryCounts } from './counts'

/** The frozen map from sub-entry id to count; zero, loading and failed counts are left out. */
export function useSubEntryCounts(questions?: CountRead<ApprovalGrantsResponse>): SubEntryCounts {
  const needsYou = useNeedsYou()
  const watches = useWatches()
  const needsYouCount = countOf(needsYou, (data) => data.total)
  const watchCount = countOf(watches, (data) => data.total)
  const questionCount = countOf(questions, (data) => data.grants?.length ?? 0)
  return useMemo(
    () => subEntryCounts({ needsYou: needsYouCount, questions: questionCount, watches: watchCount }),
    [needsYouCount, questionCount, watchCount],
  )
}
