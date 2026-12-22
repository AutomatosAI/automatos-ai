'use client'

/**
 * PRD-291 §4.2 (US-106) — the head's controls. Both take no props: they sit inside the open agent and read
 * `useAgentPage()`. The head places them and draws Save itself.
 * - `AgentStatusControl`, beside the name, for a person who may edit: the status (Error while the agent
 *   cannot run) and the two choices, Active and Paused (D9). It saves at once, apart from the page's Save,
 *   and asks first only when the agent has tasks in progress. A viewer gets the head's read-only pill.
 * - `AgentHeadActions`, on the right before Save: Chat (`/chat?agent=<id>`, for everyone), and Pin to Chat
 *   or Unpin from Chat (an editor only). A workspace admin also gets History: who changed the agent, in the
 *   audit log (PRD-313 US-301).
 */
import Link from 'next/link'
import { History, MessageSquare } from 'lucide-react'

import { AGENT_LINK_PARAM } from '@/components/chatbot/agent-link'
import { auditHistoryHref } from '@/components/command-center/governance/audit-history'
import { Button } from '@/components/ui/button'
import { useMayManageKnowledge } from '@/hooks/use-may-manage-knowledge'
import { useAgentPage } from './agent-page-context'
import { HISTORY } from './agent-page-copy'
import { CHAT } from './head-actions/head-actions-copy'
import { PinButton } from './head-actions/pin-button'
import { StatusConfirm } from './head-actions/status-confirm'
import { StatusMenu } from './head-actions/status-menu'
import { choiceOf } from './head-actions/status-model'
import { useStatusChange } from './head-actions/use-status-change'

/** The chat with this agent picked (components/chatbot/agent-link.tsx). */
export function chatHref(agentId: number): string {
  return `/chat?${AGENT_LINK_PARAM}=${agentId}`
}

export function AgentStatusControl() {
  const { agent, status, refetch } = useAgentPage()
  const current = choiceOf(agent.status)
  const change = useStatusChange(agent.id, current, refetch)
  const { step } = change
  return (
    <div className="flex flex-wrap items-center gap-2">
      <StatusMenu status={status} current={current} busy={step.kind !== 'idle'} onChoose={change.choose} />
      {change.failure && <span role="alert" className="text-xs text-destructive" data-testid="agent-status-failure">{change.failure}</span>}
      <StatusConfirm
        agentName={agent.name}
        asking={step.kind === 'asking' ? { choice: step.choice, count: step.count } : null}
        onConfirm={change.confirm}
        onCancel={change.cancel}
      />
    </div>
  )
}

export function AgentHeadActions() {
  const { agent, agentId, canEdit } = useAgentPage()
  const isAdmin = useMayManageKnowledge() // the gate the audit log has too: governance/admin-only.tsx
  return (
    <>
      {isAdmin && (
        <Button asChild variant="outline">
          <Link href={auditHistoryHref('agent', agentId, agent.name)} data-testid="agent-history">
            <History className="mr-2 h-4 w-4" aria-hidden="true" />
            {HISTORY}
          </Link>
        </Button>
      )}
      <Button asChild variant="outline">
        <Link href={chatHref(agentId)} data-testid="agent-chat">
          <MessageSquare className="mr-2 h-4 w-4" aria-hidden="true" />
          {CHAT}
        </Link>
      </Button>
      {canEdit && <PinButton agentId={agentId} />}
    </>
  )
}
