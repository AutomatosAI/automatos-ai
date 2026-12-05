'use client'

/**
 * PRD-291 §4.5 on the shared draft (PRD-293 US-401) — what the agent page tells the shared registry and leave
 * guard: its areas are its tabs, in the tab row's order, with their names; a move between one agent's tabs is
 * the same page and never asks; the question names the agent ("This agent" on the New agent form).
 */
import type { ReactNode } from 'react'

import { DraftProvider } from '@/components/shared/page/draft/draft-registry'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { LeaveGuard } from '@/components/shared/page/draft/leave-guard'
import type { LeaveWording } from '@/components/shared/page/draft/leave-guard'
import { AGENT_PAGE_TABS, agentSegmentOf } from '@/lib/agents/agent-address'
import { AGENT_TAB_LABELS, leaveQuestion } from './agent-page-copy'

/** The agent page's areas: its tabs, in the tab row's order. */
export const AGENT_DRAFT_AREAS: readonly DraftArea[] = AGENT_PAGE_TABS.map((tab) => ({ id: tab, label: AGENT_TAB_LABELS[tab] }))

export const AGENT_SAVE_TEST_ID = 'agent-save'
export const AGENT_SAVE_BAR_TEST_ID = 'agent-save-bar'
const AGENT_LEAVE_DIALOG_TEST_ID = 'agent-leave-dialog'

const AGENT_LEAVE_WORDING: Partial<LeaveWording> = { question: leaveQuestion }

/** The same agent, on any of its tabs: nothing unsaved is lost, since the page stays mounted. */
export function sameAgentPage(fromPath: string, toPath: string): boolean {
  const from = agentSegmentOf(fromPath)
  return from !== null && agentSegmentOf(toPath) === from
}

export function AgentDraftProvider({ children }: { readonly children: ReactNode }) {
  return <DraftProvider areas={AGENT_DRAFT_AREAS}>{children}</DraftProvider>
}

export interface AgentLeaveGuardProps {
  /** The open agent's name, for the question; '' on the New agent form. */
  readonly agentName: string
  readonly children: ReactNode
}

export function AgentLeaveGuard({ agentName, children }: AgentLeaveGuardProps) {
  return (
    <LeaveGuard name={agentName} samePage={sameAgentPage} wording={AGENT_LEAVE_WORDING} dialogTestId={AGENT_LEAVE_DIALOG_TEST_ID}>
      {children}
    </LeaveGuard>
  )
}
