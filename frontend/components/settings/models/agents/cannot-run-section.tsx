'use client'

/**
 * PRD-287 §4.5 item 2 and §4.7 (US-405) — Settings → Models, section 2: "Agents that cannot run", between
 * the header and Default model, drawn only when the read lists at least one. Each row (`cannot-run-rows.tsx`)
 * names the agent, its model, why it cannot run, and its fix; below them, quietly, the agents running through
 * a fallback.
 *
 * Who may press a fix is the Models section's to say: `canMove` for an agent and `canManage` for Auto, both
 * given to a person who may change the section (D29: owners and admins). Anyone else reads the rows with no
 * buttons. A failed read is one plain line, never an empty section.
 */
import { AlertTriangle } from 'lucide-react'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { AGENTS_ONLY_EDITORS, CANNOT_RUN_DESCRIPTION, CANNOT_RUN_FAILED, CANNOT_RUN_TITLE, cannotRunCount, moreCannotRun } from './agent-move-copy'
import type { AgentCannotRun } from './agent-move-types'
import { CannotRunRow, FallbackList } from './cannot-run-rows'
import { useAgentsCannotRun, useFixMove } from './use-agents-cannot-run'

export interface CannotRunSectionProps {
  /** May move an agent to another model (`agents:update`). */
  canMove: boolean
  /** An owner or admin (`workspace:manage`): may also move Auto. */
  canManage: boolean
}

/** May this person press this agent's fix? */
export function mayFix(agent: AgentCannotRun, { canMove, canManage }: CannotRunSectionProps): boolean {
  if (!agent.fix || !canMove) return false
  return !agent.is_auto || canManage
}

export function CannotRunSection(props: CannotRunSectionProps) {
  const read = useAgentsCannotRun()
  const fixes = useFixMove()
  if (read.isError) {
    return <p className="text-sm text-muted-foreground" role="status" data-testid="cannot-run-failed">{CANNOT_RUN_FAILED}</p>
  }
  const answer = read.data
  if (!answer || answer.agents.length === 0) return null
  const fixesHidden = !props.canMove && answer.agents.some((agent) => agent.fix)
  return (
    <Card className="glass-card border-border/40" data-testid="cannot-run">
      <CardHeader className="pb-3">
        <CardTitle className="flex items-center gap-2 text-base">
          <AlertTriangle className="h-4 w-4 text-warning" aria-hidden="true" />
          {CANNOT_RUN_TITLE}
        </CardTitle>
        <CardDescription className="text-xs" data-testid="cannot-run-count">
          {cannotRunCount(answer.total)}. {CANNOT_RUN_DESCRIPTION}
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-3 pt-0">
        <ul className="space-y-2">
          {answer.agents.map((agent) => (
            <CannotRunRow key={agent.agent_id} agent={agent} mayFix={mayFix(agent, props)}
              moving={fixes.movingId === agent.agent_id} busy={fixes.movingId !== null}
              notMoved={fixes.notMoved[agent.agent_id] ?? null} onFix={() => fixes.press(agent.agent_id)} />
          ))}
        </ul>
        {answer.more > 0 && <p className="text-xs text-muted-foreground" data-testid="cannot-run-more">{moreCannotRun(answer.more)}</p>}
        {fixesHidden && <p className="text-xs text-muted-foreground" data-testid="cannot-run-editors-only">{AGENTS_ONLY_EDITORS}</p>}
        {answer.running_by_fallback.length > 0 && <FallbackList agents={answer.running_by_fallback} />}
      </CardContent>
    </Card>
  )
}
