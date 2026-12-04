'use client'

/**
 * PRD-292 §4.4 (US-106) — where the menus' sub-entry counts are read and drawn.
 *
 * `SubEntryCountsScope` reads the counts only for Command Centre's sub-entries, and only while they
 * are `shown` (an open group in an open menu, or the folded rail's small menu while it is open).
 * Anywhere else it hands out no counts and reads nothing, so a page with the menu on screen polls
 * nothing it did not poll before. The open questions are read for anyone with a workspace role
 * (PRD-292: every role reads them, `mayReadQuestions`); someone with none would get a 403 every 30
 * seconds, so for them Questions has no count.
 *
 * `SubEntryText` draws a sub-entry's label and, when it has a count, a small muted pill after it in
 * the menu's own look. The pill is hidden from a screen reader: the link carries the count in words
 * in its name instead (`subEntryLinkName`, "Summary, 16 waiting").
 */
import type { ReactNode } from 'react'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useQuestions } from '@/hooks/use-approval-grants'
import type { MenuChild } from '@/lib/menu/types'
import { COUNTED_ENTRY_ID, NO_COUNTS, mayReadQuestions, type SubEntryCounts } from './counts'
import { useSubEntryCounts } from './use-sub-entry-counts'

/** Draws a list of sub-entries with the counts it is handed. */
export type DrawWithCounts = (counts: SubEntryCounts) => ReactNode

interface CountsProps {
  readonly draw: DrawWithCounts
}

/** For anyone with a workspace role: Needs you, watches and the open questions. */
function CountsWithQuestions({ draw }: CountsProps) {
  const questions = useQuestions()
  const counts = useSubEntryCounts(questions)
  return <>{draw(counts)}</>
}

/** For someone with no workspace role: Needs you and watches; the questions list is never asked for. */
function CountsWithoutQuestions({ draw }: CountsProps) {
  const counts = useSubEntryCounts()
  return <>{draw(counts)}</>
}

interface SubEntryCountsScopeProps extends CountsProps {
  /** The entry whose sub-entries are drawn. */
  readonly entryId: string
  /** Its sub-entries are on screen. */
  readonly shown: boolean
}

/** Command Centre's sub-entries on screen: the reads the person's workspace role allows. */
function CountsForRole({ draw }: CountsProps) {
  const workspaceRole = useWorkspaceOptional()?.workspace?.role
  if (mayReadQuestions(workspaceRole)) return <CountsWithQuestions draw={draw} />
  return <CountsWithoutQuestions draw={draw} />
}

/** Hands `draw` the counts for `entryId`'s sub-entries: read only for Command Centre while shown. */
export function SubEntryCountsScope({ entryId, shown, draw }: SubEntryCountsScopeProps) {
  if (!shown || entryId !== COUNTED_ENTRY_ID) return <>{draw(NO_COUNTS)}</>
  return <CountsForRole draw={draw} />
}

interface SubEntryTextProps {
  readonly child: MenuChild
  /** 0 draws no count. */
  readonly count: number
  /** The menu's look for the count's pill. */
  readonly countClassName: string
}

/** A sub-entry's label, then its count as a pill when it has one (heard through the link's name). */
export function SubEntryText({ child, count, countClassName }: SubEntryTextProps) {
  return (
    <>
      <span>{child.label}</span>
      {count > 0 && (
        <span aria-hidden className={countClassName} data-sub-entry-count="">
          {count}
        </span>
      )}
    </>
  )
}
