'use client'

/**
 * PRD-291 §4.8 — one agent in the Roster's Grid view. The whole card is a link to the agent's page (D5: its
 * "⋮" menu is gone; pin, pause and delete are on the page). It shows the icon, name, pin mark and subtitle,
 * then the status and the model; below them its capabilities and what it has done, each only when it has
 * some (PRD-315 4.14), so a new agent's card is two rows.
 */
import Link from 'next/link'
import { motion } from 'framer-motion'
import { Bot, Terminal } from 'lucide-react'

import { StatusBadge } from '@/components/shared'
import { runtimeBadge } from '@/components/agents/runtime-section'
import { agentHref } from '@/lib/agents/agent-address'
import type { PageAgent } from '../page/agent-page-types'
import { PINNED_MARK } from './roster-copy'
import { cardLabel } from './roster-model'
import { RosterCapabilities } from './roster-capabilities'
import { RosterFacts } from './roster-facts'
import { modelNameOf, providerToneOf, RosterIcon } from './roster-icon'
import type { RosterCardProps } from './roster-row'
import { PinMark, RosterStatus, RosterSubtitle } from './roster-status'

const CARD_ICON_SIZE = 40
const ENTER_SECONDS = 0.5
const STAGGER_SECONDS = 0.1
/** The longest a card waits to come in, so a long Roster is not still arriving seconds later. */
const MAX_DELAY_SECONDS = 0.4

function ModelChip({ agent, cliRegistry }: Pick<RosterCardProps, 'cliRegistry'> & { readonly agent: PageAgent }) {
  const session = runtimeBadge(agent.configuration, cliRegistry)
  if (session) {
    return (
      <StatusBadge size="sm" status="primary" className="min-w-0 max-w-full">
        <Terminal className="mr-0.5 h-2.5 w-2.5 shrink-0" aria-hidden="true" />
        <span className="truncate" title={session.text}>{session.text}</span>
      </StatusBadge>
    )
  }
  const modelName = modelNameOf(agent)
  return (
    <StatusBadge size="sm" status={providerToneOf(agent)} className="min-w-0 max-w-full">
      <Bot className="mr-0.5 h-2.5 w-2.5 shrink-0" aria-hidden="true" />
      <span className="truncate" title={modelName}>{modelName}</span>
    </StatusBadge>
  )
}

export function RosterCard({ entry, mappings, cliRegistry, index }: RosterCardProps & { readonly index: number }) {
  const { agent } = entry
  return (
    <motion.div
      className="h-full min-w-0"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: ENTER_SECONDS, delay: Math.min(index * STAGGER_SECONDS, MAX_DELAY_SECONDS) }}
    >
      <Link
        href={agentHref(agent.id)}
        aria-label={cardLabel(entry, PINNED_MARK)}
        data-testid="agent-card"
        data-agent={agent.id}
        className="glass-card card-glow flex h-full min-w-0 flex-col gap-3 overflow-hidden p-4 text-foreground no-underline transition-all duration-300 hover:border-primary/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <div className="flex min-w-0 items-center gap-3">
          <RosterIcon agent={agent} mappings={mappings} size={CARD_ICON_SIZE} plainSize="w-10 h-10" />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5">
              <h3 className="truncate font-semibold">{agent.name}</h3>
              {entry.pinned && <PinMark />}
            </div>
            <RosterSubtitle entry={entry} className="block text-xs text-muted-foreground" />
          </div>
        </div>
        <div className="flex min-w-0 items-center gap-2">
          <RosterStatus status={entry.status} />
          <ModelChip agent={agent} cliRegistry={cliRegistry} />
        </div>
        <RosterCapabilities agent={agent} />
        <RosterFacts agent={agent} />
      </Link>
    </motion.div>
  )
}
