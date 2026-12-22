'use client'

/**
 * PRD-291 §4.8 — one agent in the Roster's Grid view. The whole card is a link to the agent's page (D5: its
 * "⋮" menu is gone; pin, pause and delete are on the page). It shows the icon, name, pin mark and subtitle,
 * the status and the model, the success rate, tasks and capabilities, and when it was created.
 */
import Link from 'next/link'
import { motion } from 'framer-motion'
import { Bot, Terminal } from 'lucide-react'

import { StatusBadge } from '@/components/shared'
import { runtimeBadge } from '@/components/agents/runtime-section'
import { agentHref } from '@/lib/agents/agent-address'
import type { PageAgent } from '../page/agent-page-types'
import {
  NOT_AVAILABLE, PINNED_MARK, SUCCESS_RATE, TASKS_COMPLETED, CAPABILITIES, UNKNOWN_DATE, createdOn,
} from './roster-copy'
import { capabilityCountOf, cardLabel, successRateOf, tasksCompletedOf } from './roster-model'
import { RosterCapabilities } from './roster-capabilities'
import { modelNameOf, providerToneOf, RosterIcon } from './roster-icon'
import type { RosterCardProps } from './roster-row'
import { PinMark, RosterStatus, RosterSubtitle } from './roster-status'

const CARD_ICON_SIZE = 40
const ENTER_SECONDS = 0.5
const STAGGER_SECONDS = 0.1
const PERCENT = 100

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

function SuccessBar({ agent }: { readonly agent: PageAgent }) {
  const rate = successRateOf(agent)
  return (
    <div className="mb-4">
      <div className="mb-1 flex justify-between text-xs text-muted-foreground">
        <span>{SUCCESS_RATE}</span>
        <span>{rate === null ? NOT_AVAILABLE : `${(rate * PERCENT).toFixed(1)}%`}</span>
      </div>
      <div className="h-2 w-full rounded-full bg-secondary">
        <div
          className="h-2 rounded-full bg-gradient-to-r from-primary to-[hsl(var(--destructive))] transition-all duration-300"
          style={{ width: `${rate === null ? 0 : rate * PERCENT}%` }}
        />
      </div>
    </div>
  )
}

function Numbers({ agent }: { readonly agent: PageAgent }) {
  return (
    <div className="mb-4 grid grid-cols-2 gap-4">
      <div>
        <p className="text-lg font-bold">{tasksCompletedOf(agent)}</p>
        <p className="text-xs text-muted-foreground">{TASKS_COMPLETED}</p>
      </div>
      <div>
        <p className="text-lg font-bold">{capabilityCountOf(agent)}</p>
        <p className="text-xs text-muted-foreground">{CAPABILITIES}</p>
      </div>
    </div>
  )
}

export function RosterCard({ entry, mappings, cliRegistry, index }: RosterCardProps & { readonly index: number }) {
  const { agent } = entry
  return (
    <motion.div
      className="h-full min-w-0"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: ENTER_SECONDS, delay: index * STAGGER_SECONDS }}
    >
      <Link
        href={agentHref(agent.id)}
        aria-label={cardLabel(entry, PINNED_MARK)}
        data-testid="agent-card"
        data-agent={agent.id}
        className="glass-card card-glow flex h-full min-w-0 flex-col overflow-hidden p-6 text-foreground no-underline transition-all duration-300 hover:border-primary/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        <div className="mb-4 flex min-w-0 items-center space-x-3">
          <RosterIcon agent={agent} mappings={mappings} size={CARD_ICON_SIZE} plainSize="w-10 h-10" />
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5">
              <h3 className="truncate font-semibold">{agent.name}</h3>
              {entry.pinned && <PinMark />}
            </div>
            <RosterSubtitle entry={entry} className="block text-xs text-muted-foreground" />
          </div>
        </div>
        <div className="mb-4 flex min-w-0 items-center gap-2">
          <RosterStatus status={entry.status} />
          <ModelChip agent={agent} cliRegistry={cliRegistry} />
        </div>
        <SuccessBar agent={agent} />
        <Numbers agent={agent} />
        <RosterCapabilities agent={agent} />
        <p className="mt-auto pt-3 text-xs text-muted-foreground">
          {createdOn(agent.created_at ? new Date(agent.created_at).toLocaleDateString() : UNKNOWN_DATE)}
        </p>
      </Link>
    </motion.div>
  )
}
