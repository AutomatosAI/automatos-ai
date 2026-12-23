'use client'

/**
 * PRD-291 §4.2 — the head: for a viewer, the shared line "You have read-only access." first (§4.7); then the icon,
 * the name with the status, the job title and category, and the model line in mono; on the right the head's
 * actions and Save. Under it, on every tab, the cannot-run band.
 */
import { PremiumIcon } from '@/components/shared'
import { SaveButton } from '@/components/shared/page/draft/save-bar'
import { ReadOnlyLine } from '@/components/shared/page/read-only-line'
import { cn } from '@/lib/utils'
import { AGENT_SAVE_TEST_ID } from './agent-draft'
import { useAgentPage } from './agent-page-context'
import { AgentHeadActions, AgentStatusControl } from './agent-head-actions'
import { modelLineOf, roleLineOf } from './agent-head-model'
import { CannotRunBand } from './cannot-run-band'
import { STATUS_DOT_CLASS } from './cannot-run-model'
import type { AgentStatusView } from './cannot-run-model'

const HEAD_ICON_SIZE = 28

/** The status as a word with its dot: the viewer's, who has no control. */
export function StatusPill({ status }: { readonly status: AgentStatusView }) {
  return (
    <span data-testid="agent-status-pill"
      className={cn('inline-flex h-[26px] items-center gap-1.5 rounded-full border border-border px-2.5 text-xs',
        status.tone === 'error' ? 'text-destructive' : 'text-foreground')}>
      <span className={cn('h-[7px] w-[7px] rounded-full', STATUS_DOT_CLASS[status.tone])} aria-hidden="true" />
      {status.word}
    </span>
  )
}

export function AgentHead() {
  const { agent, canEdit, status, cannotRun } = useAgentPage()
  const modelLine = modelLineOf(agent)
  return (
    <header className="bg-background px-4 md:px-10" data-testid="agent-head">
      {!canEdit && <ReadOnlyLine testId="agent-read-only" className="mt-4" />}
      <div className="flex flex-wrap items-start justify-between gap-6 pb-4 pt-6">
        <div className="flex min-w-0 gap-4">
          <span className="grid h-[52px] w-[52px] shrink-0 place-items-center rounded-xl bg-muted" aria-hidden="true">
            <PremiumIcon name={agent.premium_icon} size={HEAD_ICON_SIZE} />
          </span>
          <div className="flex min-w-0 flex-col gap-1.5">
            <div className="flex flex-wrap items-center gap-3">
              <h1 className="font-serif text-[28px] font-medium leading-tight text-foreground">{agent.name}</h1>
              {canEdit ? <AgentStatusControl /> : <StatusPill status={status} />}
            </div>
            <div className="text-sm text-muted-foreground">{roleLineOf(agent)}</div>
            {modelLine && <div className="font-mono text-xs text-muted-foreground" data-testid="agent-model-line">{modelLine}</div>}
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <AgentHeadActions />
          <SaveButton canEdit={canEdit} testId={AGENT_SAVE_TEST_ID} />
        </div>
      </div>
      <CannotRunBand agentId={agent.id} reasons={cannotRun} />
    </header>
  )
}
