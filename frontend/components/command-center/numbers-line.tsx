'use client'

/**
 * PRD-315 4.9: what the Command Center's numbers say while they are folded: the few that ask for something, each a
 * link to its list. "3 need you, 2 running, 1 failed in 24h". Both styles draw it (Studio's `numbers-fold.tsx`,
 * Classic's `activity/classic-numbers.tsx`).
 *
 * Each number is one a card reads: ATTENTION's, WORKING's and ERRORS'. A read on its way says nothing; one that
 * failed says it could not be read, never a 0. The errors are read for whoever administers the workspace, as
 * Analytics is: the server refuses anyone else, so the line does not ask for them.
 */
import type { ReactNode } from 'react'
import Link from 'next/link'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { useActivityStats } from '@/hooks/use-activity-api'
import { useErrorsBySubsystem } from '@/hooks/use-analytics-api'
import { useNeedsYou } from '@/hooks/use-needs-you'
import { NUMBER_CARD_HREFS, errorsHref, isWorkspaceAdmin } from '@/lib/command-center/number-links'
import { periodWindowLabel, type CommandCenterPeriod } from '@/lib/command-center/period'
import { useRole } from '@/lib/theme-sdk/context'
import { cn } from '@/lib/utils'

import type { CardRead } from './number-card'

/** The folded line's name for a screen reader. */
export const FOLDED_NUMBERS_LABEL = 'Workforce numbers'
/** After a number's name when its read failed. */
export const COULD_NOT_BE_READ = 'could not be read'

const LINE_CLASS =
  'flex shrink-0 flex-wrap items-center gap-x-5 gap-y-1 rounded-[10px] border border-border bg-card px-4 py-1.5'

interface LineNumberProps {
  /** The number; undefined while it is being read. */
  readonly count: number | undefined
  readonly failed: boolean
  /** What it is called when there is no number to say. */
  readonly name: string
  /** The words after the number. */
  readonly words: string
  /** Anything but 0 asks for something: it is written in the alarm colour. */
  readonly alarm?: boolean
  readonly href: string
}

/** One number and its words, a link to the list behind it. */
function LineNumber({ count, failed, name, words, alarm = false, href }: LineNumberProps) {
  if (count === undefined && !failed) return null
  return (
    <Link href={href} className={cn('inline-flex items-center rounded-sm text-[13px] hover:underline', TOUCH_TARGET, FOCUS_RING)}>
      {count === undefined ? (
        <span className="text-muted-foreground">{`${name} ${COULD_NOT_BE_READ}`}</span>
      ) : (
        <span>
          <span className={cn('font-semibold tabular-nums', alarm && count > 0 && 'text-destructive')}>{count}</span>
          {` ${words}`}
        </span>
      )}
    </Link>
  )
}

/** A read's number, and whether it failed with none to show. */
function numberOf<T>(read: CardRead<T>, pick: (data: T) => number | undefined): Pick<LineNumberProps, 'count' | 'failed'> {
  const count = read.data === undefined ? undefined : pick(read.data)
  return { count, failed: count === undefined && (read.isError === true || read.data !== undefined) }
}

/** The failed runs and tickets Activity lists for the page's period (PRD-315 3.1), which is what the link opens. */
function FailedNumber({ period }: { period: CommandCenterPeriod }) {
  const errors = numberOf(useErrorsBySubsystem(period), (data) => data.failures?.total)
  const words = `failed in ${periodWindowLabel(period)}`
  return <LineNumber {...errors} name="What failed" words={words} alarm href={errorsHref(period)} />
}

/** The folded line: the numbers, then the fold's own button, which opens the rest. */
export function NumbersLine({ period, button }: { period: CommandCenterPeriod; button: ReactNode }) {
  const { workspaceRole, systemRole } = useRole()
  const waiting = numberOf(useNeedsYou(), (data) => data.total)
  const running = numberOf(useActivityStats(period), (data) => data.working_now)
  return (
    <div className={LINE_CLASS} role="group" aria-label={FOLDED_NUMBERS_LABEL}>
      <LineNumber
        {...waiting}
        name="What needs you"
        words={waiting.count === 1 ? 'needs you' : 'need you'}
        alarm
        href={NUMBER_CARD_HREFS.needsYou}
      />
      <LineNumber {...running} name="What is running" words="running" href={NUMBER_CARD_HREFS.working} />
      {isWorkspaceAdmin(workspaceRole, systemRole) && <FailedNumber period={period} />}
      <span className="ml-auto">{button}</span>
    </div>
  )
}
