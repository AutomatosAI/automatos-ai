'use client'

/**
 * PRD-315 4.14: what an agent has done, in one short line: when it last ran, its tasks, its success rate and
 * its team. Each is drawn only when the agent has it, so a new agent has no "0" and no "N/A".
 */
import { Users } from 'lucide-react'

import { formatRelative } from '@/lib/format-relative'
import { cn } from '@/lib/utils'
import type { PageAgent } from '../page/agent-page-types'
import { lastRunTitle, ranLine, successLine, tasksLine } from './roster-copy'
import { lastRunOf, provenSuccessRateOf, tasksCompletedOf, teamOf } from './roster-model'

/** "Ran 2h ago", with the full date and time on hover; nothing for an agent that never ran. */
export function LastRun({ agent, className }: { readonly agent: PageAgent; readonly className?: string }) {
  const when = lastRunOf(agent)
  if (!when) return null
  return (
    <time
      dateTime={when}
      title={lastRunTitle(new Date(when).toLocaleString())}
      className={cn('shrink-0 whitespace-nowrap', className)}
      data-testid="roster-last-run"
    >
      {ranLine(formatRelative(when))}
    </time>
  )
}

export function RosterFacts({ agent }: { readonly agent: PageAgent }) {
  const tasks = tasksCompletedOf(agent)
  const rate = provenSuccessRateOf(agent)
  const team = teamOf(agent)
  if (!lastRunOf(agent) && tasks === 0 && rate === null && !team) return null
  return (
    <p className="mt-auto flex min-w-0 flex-wrap items-center gap-x-3 gap-y-0.5 text-xs text-muted-foreground" data-testid="roster-facts">
      <LastRun agent={agent} />
      {tasks > 0 && <span>{tasksLine(tasks)}</span>}
      {rate !== null && <span>{successLine(rate)}</span>}
      {team && (
        <span className="flex min-w-0 items-center gap-1">
          <Users className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span className="truncate" title={team}>{team}</span>
        </span>
      )}
    </p>
  )
}
