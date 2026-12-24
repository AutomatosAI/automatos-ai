'use client'

/**
 * PRD-291 — what every part of the open agent reads: the agent, whether the person may change it, the open
 * tab, why it cannot run, a refetch, and the guarded navigation.
 */
import { createContext, useContext, useMemo } from 'react'
import type { ReactNode } from 'react'

import type { AgentPageTab } from '@/lib/agents/agent-address'
import type { PageAgent } from './agent-page-types'
import type { AgentStatusView, CannotRunReason } from './cannot-run-model'
import { useLeaveNavigate } from '@/components/shared/page/draft/leave-guard'

export interface AgentPageContextValue {
  readonly agentId: number
  /**
   * The agent as `GET /api/agents/{id}` answered it (read when the page opens and when the agents are invalidated,
   * not polled), with the list's `unavailable`.
   */
  readonly agent: PageAgent
  /**
   * Whether the person may change this agent: false for a workspace viewer (the workspace's `canEdit`,
   * PRD-195). A viewer sees every tab and value and changes nothing.
   */
  readonly canEdit: boolean
  /** The tab the address names. */
  readonly tab: AgentPageTab
  /** Why the agent cannot run, from both reads; empty when it can. */
  readonly cannotRun: readonly CannotRunReason[]
  /** The status as the page reads it (D9): Active, Paused, or Error when it cannot run. */
  readonly status: AgentStatusView
  /** Reads the agent and its model_config again. */
  refetch(): void
  /** Goes to `href`, asking Save, Discard or Stay first when that leaves this agent with unsaved changes. */
  navigate(href: string): void
}

const AgentPageContext = createContext<AgentPageContextValue | null>(null)

export interface AgentPageProviderProps {
  readonly value: Omit<AgentPageContextValue, 'navigate'>
  readonly children: ReactNode
}

export function AgentPageProvider({ value, children }: AgentPageProviderProps) {
  const navigate = useLeaveNavigate()
  const full = useMemo<AgentPageContextValue>(() => ({ ...value, navigate }), [value, navigate])
  return <AgentPageContext.Provider value={full}>{children}</AgentPageContext.Provider>
}

/** The open agent. Only inside the agent page's open agent (every tab, the head and its actions). */
export function useAgentPage(): AgentPageContextValue {
  const value = useContext(AgentPageContext)
  if (!value) throw new Error('useAgentPage must be used inside the open agent (AgentPageProvider)')
  return value
}
