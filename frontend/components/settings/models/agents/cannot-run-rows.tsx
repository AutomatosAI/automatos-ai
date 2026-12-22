'use client'

/**
 * PRD-287 §4.7 (US-405) — one row of "Agents that cannot run": the agent's name (Auto is named "Auto"), its
 * model and provider, the server's sentence for why, and the fix. The fix is one press, "Move to <model>",
 * when the read offers one and the person may move the agent; otherwise the sentence's own way out stands.
 * A row whose key is missing or refused also links to that provider's block under Providers. A move the
 * server refused shows its reason on the row.
 *
 * Beside them, the agents that run through a fallback (R6), each with the server's sentence.
 */
import { AlertTriangle, Loader2 } from 'lucide-react'

import { routeText } from '@/components/models/model-copy'
import { Button } from '@/components/ui/button'
import { canonicalProvider } from '@/lib/api/model-policy'
import { providerBlockAnchor } from '@/lib/settings/models-links'
import {
  GO_TO_PROVIDER, NOT_MOVED_TITLE, RUNNING_BY_FALLBACK_TITLE, goToProviderFor, moveAgentToFix, moveToFix,
} from './agent-move-copy'
import { KEY_REASONS } from './agent-move-types'
import type { AgentByFallback, AgentCannotRun } from './agent-move-types'
import { agentName } from './key-follow-up-view'

export interface CannotRunRowProps {
  agent: AgentCannotRun
  /** The person may press the fix (it exists, and they may move this agent). */
  mayFix: boolean
  /** This row's fix is being moved now. */
  moving: boolean
  /** Some move is under way: no other press until it answers. */
  busy: boolean
  /** Why the server did not move it, after a press; null otherwise. */
  notMoved: string | null
  onFix: () => void
}

function ProviderLink({ agent }: { agent: AgentCannotRun }) {
  if (!KEY_REASONS.has(agent.reason.code)) return null
  return (
    <a href={`#${providerBlockAnchor(canonicalProvider(agent.provider))}`} className="text-xs text-primary hover:underline"
      aria-label={goToProviderFor(agent.provider_label)} data-testid="cannot-run-provider-link">
      {GO_TO_PROVIDER}
    </a>
  )
}

export function CannotRunRow({ agent, mayFix, moving, busy, notMoved, onFix }: CannotRunRowProps) {
  const name = agentName(agent)
  const fix = mayFix ? agent.fix : null
  return (
    <li className="space-y-1.5 rounded-2xl border border-border/30 bg-secondary/20 p-3" data-testid="cannot-run-agent"
      data-agent={agent.agent_id} data-reason={agent.reason.code}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className="min-w-0 flex-1 text-sm">
          <span className="font-medium">{name}</span>
          <span className="text-muted-foreground"> · {routeText(agent.model_id, agent.provider_label)}</span>
        </p>
        {fix && (
          <Button type="button" variant="outline" size="sm" className="rounded-full text-xs" disabled={busy} onClick={onFix}
            aria-label={moveAgentToFix(name, fix.display_name, fix.provider_label)}>
            {moving && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
            {moveToFix(fix.display_name)}
          </Button>
        )}
      </div>
      <p className="flex items-start gap-1.5 text-xs text-warning" data-testid="cannot-run-reason">
        <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" aria-hidden="true" />
        {agent.reason.message}
      </p>
      <ProviderLink agent={agent} />
      {notMoved && (
        <p role="alert" className="text-xs text-destructive" data-testid="cannot-run-not-moved">{NOT_MOVED_TITLE}: {notMoved}</p>
      )}
    </li>
  )
}

export function FallbackList({ agents }: { agents: readonly AgentByFallback[] }) {
  return (
    <div className="space-y-1" data-testid="running-by-fallback">
      <p className="text-xs font-medium text-muted-foreground">{RUNNING_BY_FALLBACK_TITLE}</p>
      <ul className="space-y-0.5 text-xs text-muted-foreground">
        {agents.map((agent) => (
          <li key={agent.agent_id} data-testid="fallback-agent">
            {agentName(agent)} · {routeText(agent.model_id, agent.provider_label)}: {agent.message}
          </li>
        ))}
      </ul>
    </div>
  )
}
