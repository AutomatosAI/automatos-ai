'use client'

import { useNeedsYou } from '@/hooks/use-needs-you'
import { useWatches } from '@/hooks/use-watches-api'
import { useQuestions } from '@/hooks/use-approval-grants'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { countOf, mayReadQuestions } from '@/components/layout/nav-sub-entries/counts'
import type { CommandCenterSection } from '@/lib/command-center/sections'

export type SectionCounts = Readonly<Partial<Record<CommandCenterSection, number>>>

/**
 * PRD-292 §4.4 (D2, D3) — the counts the Command Center's own row of sections carries, in both styles: only the
 * sections that ask for action. Summary carries the Needs-you total (the number its Needs you list counts, PRD-252
 * R5), Watchlist the live watches (PRD-204 S11), Questions the open question grants (PRD-225). Board, Calendar,
 * Activity and Governance carry none: Board's old badge was the Needs-you total, and Calendar and Activity counted
 * volume.
 *
 * Each read becomes a number by the menu's rule (`countOf`): 0 while loading or after a failed fetch, so the row
 * and the menu's counts never disagree. The open questions are read for anyone with a workspace role (PRD-292: every
 * role reads them; `mayReadQuestions`), as in the menu: someone with none would be refused every 30 seconds.
 */
export function useSectionCounts(): SectionCounts {
  const workspaceRole = useWorkspaceOptional()?.workspace?.role
  const needsYou = useNeedsYou()
  const watchlist = useWatches()
  const mayRead = mayReadQuestions(workspaceRole)
  const questions = useQuestions({ enabled: mayRead })
  return {
    summary: countOf(needsYou, (data) => data.total),
    watchlist: countOf(watchlist, (data) => data.total),
    // A disabled read can still hand back an answer cached by another reader: it is not this role's to count.
    questions: mayRead ? countOf(questions, (data) => data.grants?.length ?? 0) : 0,
  }
}
