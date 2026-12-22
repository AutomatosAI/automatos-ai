'use client'

/**
 * Who answers in this chat: Auto, which picks the best agent for each message, or one agent the person picks. The
 * trigger sits in the message box's row (composer-actions.tsx).
 *
 * PRD-315 5.2: pinned agents are the menu's first group, pinned and unpinned right here (the same pins as on the
 * agent's page, hooks/use-pinned-agents.ts); a pinned agent shows there and not again below. The picked agent's tools
 * are here too, not in the message box's row.
 */
import { useEffect, useState } from 'react'
import { Bot, ChevronDown, Loader2 } from 'lucide-react'

import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useWorkspace } from '@/components/workspace-provider'
import { MAX_PINNED, usePinnedAgents } from '@/hooks/use-pinned-agents'
import { apiClient } from '@/lib/api-client'
import { cn } from '@/lib/utils'

import { AgentGroup, AgentTools, PickRow, type AgentPins } from './agent-picker-rows'
import { AUTO_CTO_SLUG, isSessionAgent, type Agent } from './agent-types'

export { isSessionAgent, type Agent } from './agent-types'

const ACTIVE_AGENTS = '/api/agents/?status=active'
const AUTO_LINE = 'Picks the best agent for each message'
const PINS_FULL = `You have ${MAX_PINNED} pinned, the most there can be. Unpin one to pin another.`

export interface AgentSelectorProps {
  selectedAgentId?: number | null
  onAgentChange: (agentId: number | null) => void
  /** PRD-40: one of the picked agent's tools was chosen, so its suggestions are asked for. */
  onToolIconClick?: (toolName: string) => void
}

/** The workspace's active agents. */
function useActiveAgents(workspace: unknown, isWorkspaceLoading: boolean) {
  const [agents, setAgents] = useState<Agent[]>([])
  const [isLoading, setIsLoading] = useState(true)

  useEffect(() => {
    if (isWorkspaceLoading) return
    // Asked even with no workspace (sign-in failed): the client sends the one it kept, when there is one.
    apiClient.request<Agent[] | { agents?: Agent[] }>(ACTIVE_AGENTS)
      .then((data) => setAgents(Array.isArray(data) ? data : data.agents || []))
      .catch((error) => console.error('Failed to load agents:', error))
      .finally(() => setIsLoading(false))
  }, [isWorkspaceLoading, workspace])

  return { agents, isLoading }
}

/** The menu's groups: the pinned agents in the order they were pinned, then the rest where they always were. */
function grouped(agents: readonly Agent[], pinnedIds: readonly number[]) {
  const rest = agents.filter((agent) => !pinnedIds.includes(agent.id))
  return {
    pinned: pinnedIds.flatMap((id) => agents.find((agent) => agent.id === id) ?? []),
    builders: rest.filter((agent) => agent.is_system_agent && agent.slug === AUTO_CTO_SLUG),
    workspace: rest.filter((agent) => !agent.is_system_agent),
  }
}

/** What the trigger shows: who answers now. */
function PickedAgent({ agent }: { readonly agent?: Agent }) {
  const isBuilder = agent?.slug === AUTO_CTO_SLUG
  const name = isBuilder ? 'Auto CTO' : agent?.name ?? 'Auto'
  return (
    <>
      <Bot className={cn('h-3 w-3 shrink-0', isBuilder ? 'text-success' : 'text-primary')} aria-hidden="true" />
      <span className={cn('max-w-[88px] truncate sm:max-w-[120px]', agent && 'font-medium', isBuilder && 'text-success')}>
        {name}
      </span>
      {isSessionAgent(agent) && (
        <span className="text-[10px] text-muted-foreground" data-testid="agent-selector-session">· session</span>
      )}
    </>
  )
}

export function AgentSelector({ selectedAgentId, onAgentChange, onToolIconClick }: AgentSelectorProps) {
  const { workspace, isLoading: isWorkspaceLoading } = useWorkspace()
  const { agents, isLoading } = useActiveAgents(workspace, isWorkspaceLoading)
  const { pinnedIds, pin, unpin } = usePinnedAgents(workspace?.id?.toString() ?? '')
  const selectedAgent = agents.find((agent) => agent.id === selectedAgentId)
  const groups = grouped(agents, pinnedIds)
  const isFull = pinnedIds.length >= MAX_PINNED

  const isPinned = (agentId: number) => pinnedIds.includes(agentId)
  const pins: AgentPins = {
    isPinned,
    full: isFull,
    toggle: (agentId) => (isPinned(agentId) ? unpin(agentId) : pin(agentId)),
  }
  const shared = { pickedId: selectedAgentId, onPick: onAgentChange, pins }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          aria-label={isLoading ? 'Loading agents' : 'Select agent'}
          className={cn(
            'h-9 min-w-0 gap-2 rounded-full border-2 border-primary/20 bg-black/20 px-3 text-xs text-foreground/90 hover:border-primary/40 hover:bg-primary/5',
            TOUCH_TARGET,
          )}
        >
          {isLoading ? (
            <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
          ) : (
            <PickedAgent agent={selectedAgent} />
          )}
          <ChevronDown className="h-3 w-3 shrink-0 text-primary opacity-50" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="start"
        className="max-h-[min(70vh,var(--radix-dropdown-menu-content-available-height))] w-[min(380px,calc(100vw-16px))] overflow-y-auto rounded-2xl border-primary/20 bg-background"
      >
        <PickRow name="Auto" line={AUTO_LINE} picked={!selectedAgentId} onPick={() => onAgentChange(null)} />
        <DropdownMenuSeparator />
        <AgentGroup label="Pinned" agents={groups.pinned} note={isFull ? PINS_FULL : undefined} {...shared} />
        {selectedAgent && onToolIconClick && <AgentTools agent={selectedAgent} onToolClick={onToolIconClick} />}
        {/* PRD-67: the platform's builder, for admins */}
        <AgentGroup label="Platform Builder" agents={groups.builders} {...shared} />
        <AgentGroup label="Workspace Agents" agents={groups.workspace} {...shared} />
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
