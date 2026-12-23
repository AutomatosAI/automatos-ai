'use client'

/**
 * PRD-291 §4.8 — one agent in the Roster's List view: a link to the agent's page, with its icon, name, pin
 * mark, status, last run, subtitle, model and tasks. A part the agent has none of is left out (PRD-315 4.14).
 */
import Link from 'next/link'

import type { CliRegistryEntry } from '@/components/agents/runtime-section'
import { runtimeBadge } from '@/components/agents/runtime-section'
import { agentHref } from '@/lib/agents/agent-address'
import { PINNED_MARK, tasksLine } from './roster-copy'
import { LastRun } from './roster-facts'
import { cardLabel, tasksCompletedOf } from './roster-model'
import type { RosterEntry } from './roster-model'
import { modelNameOf, RosterIcon } from './roster-icon'
import type { IconMappings } from './roster-icon'
import { PinMark, RosterStatus, RosterSubtitle } from './roster-status'

const ROW_ICON_SIZE = 36

export interface RosterCardProps {
  readonly entry: RosterEntry
  readonly mappings: IconMappings
  /** The CLI registry, so a session agent names the CLI it runs on; null until read or when none. */
  readonly cliRegistry: CliRegistryEntry[] | null
}

export function RosterRow({ entry, mappings, cliRegistry }: RosterCardProps) {
  const { agent } = entry
  const model = runtimeBadge(agent.configuration, cliRegistry)?.text ?? modelNameOf(agent)
  const tasks = tasksCompletedOf(agent)
  return (
    <Link
      href={agentHref(agent.id)}
      aria-label={cardLabel(entry, PINNED_MARK)}
      data-testid="agent-card"
      data-agent={agent.id}
      className="glass-card card-glow block p-3 text-foreground no-underline transition-all hover:border-primary/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      <div className="flex items-center gap-3">
        <RosterIcon agent={agent} mappings={mappings} size={ROW_ICON_SIZE} plainSize="w-8 h-8" />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <span className="truncate text-sm font-semibold">{agent.name}</span>
            {entry.pinned && <PinMark />}
            <RosterStatus status={entry.status} />
            <LastRun agent={agent} className="ml-auto text-xs text-muted-foreground" />
          </div>
          <div className="mt-0.5 flex items-center gap-2 text-xs text-muted-foreground">
            <RosterSubtitle entry={entry} />
            <span aria-hidden="true">&middot;</span>
            <span className="truncate" title={model}>{model}</span>
            {tasks > 0 && (
              <>
                <span aria-hidden="true">&middot;</span>
                <span className="shrink-0 whitespace-nowrap">{tasksLine(tasks)}</span>
              </>
            )}
          </div>
        </div>
      </div>
    </Link>
  )
}
