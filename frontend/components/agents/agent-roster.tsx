'use client'

/**
 * PRD-290 §4.8 — the Roster, shared by the Classic and Studio pages: the agents in a grid of cards or a
 * list, each a link to the agent's page, after the page's search and status pill. It opens no popup.
 * The page reads the agents (`roster/use-roster-data.ts`) and owns the search, the pill and the view.
 */
import { useMemo } from 'react'
import { motion } from 'framer-motion'
import { Bot } from 'lucide-react'

import { runtimeFieldsFromConfiguration, useCliAvailability } from '@/components/agents/runtime-section'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import type { ViewMode } from '@/hooks/use-view-mode'
import { LOADING_AGENTS, NO_AGENTS_BODY, NO_AGENTS_TITLE } from './roster/roster-copy'
import { visibleEntries } from './roster/roster-model'
import type { RosterEntry, RosterFilter } from './roster/roster-model'
import { RosterCard } from './roster/roster-card'
import { RosterRow } from './roster/roster-row'
import type { IconMappings } from './roster/roster-icon'

const LIST_SKELETONS = 6

export interface AgentRosterProps {
  /** Every agent, from `useRosterData`. */
  readonly entries: readonly RosterEntry[]
  readonly loading: boolean
  readonly searchTerm: string
  /** The pill in force (`effectiveFilter`). */
  readonly statusFilter: RosterFilter
  readonly viewMode: ViewMode
}

function RosterLoading({ viewMode }: { readonly viewMode: ViewMode }) {
  if (viewMode === 'list') {
    return (
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3" data-testid="roster-loading">
        {Array.from({ length: LIST_SKELETONS }, (_, i) => <div key={i} className="glass-card h-16 animate-pulse rounded-xl" />)}
      </div>
    )
  }
  return (
    <div className="flex h-64 items-center justify-center" data-testid="roster-loading">
      <div className="text-center">
        <div className="mx-auto mb-4 h-8 w-8 animate-spin rounded-full border-b-2 border-primary" />
        <p className="text-muted-foreground">{LOADING_AGENTS}</p>
      </div>
    </div>
  )
}

function RosterEmpty() {
  return (
    <motion.div className="py-12 text-center" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
      <Bot className="mx-auto mb-4 h-12 w-12 text-muted-foreground" aria-hidden="true" />
      <h3 className="mb-2 text-lg font-semibold">{NO_AGENTS_TITLE}</h3>
      <p className="mb-4 text-muted-foreground">{NO_AGENTS_BODY}</p>
    </motion.div>
  )
}

export function AgentRoster({ entries, loading, searchTerm, statusFilter, viewMode }: AgentRosterProps) {
  // A session agent's card names the CLI it runs on, so the registry is read only when one is listed.
  const hasCliAgents = entries.some((entry) => runtimeFieldsFromConfiguration(entry.agent.configuration).runtime === 'cli')
  const cliAvail = useCliAvailability(hasCliAgents)
  const { data: iconMappings } = useSystemIcons()
  const mappings: IconMappings = iconMappings ?? {}
  const shown = useMemo(() => visibleEntries(entries, searchTerm, statusFilter), [entries, searchTerm, statusFilter])
  const cliRegistry = cliAvail?.registry ?? null

  if (loading) return <RosterLoading viewMode={viewMode} />

  return (
    <div className="space-y-6" data-testid="agent-roster">
      {viewMode === 'list' ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {shown.map((entry) => (
            <RosterRow key={entry.agent.id} entry={entry} mappings={mappings} cliRegistry={cliRegistry} />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
          {shown.map((entry, index) => (
            <RosterCard key={entry.agent.id} entry={entry} index={index} mappings={mappings} cliRegistry={cliRegistry} />
          ))}
        </div>
      )}
      {shown.length === 0 && <RosterEmpty />}
    </div>
  )
}
