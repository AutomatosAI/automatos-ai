'use client'

/**
 * PRD-287 §4.6 (US-402, US-403, R16) & PRD-322 D6 — the result of a key that passed, the same wherever a
 * key is saved or tested: Settings → Models' Save key, Replace and Test, and the key form inside the model
 * popup or chat key card.
 */
import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { AlertTriangle, CheckCircle2, Loader2 } from 'lucide-react'

import { routeText } from '@/components/models/model-copy'
import { Button } from '@/components/ui/button'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { providerLabel, useProviderRegistry } from '@/hooks/use-provider-registry'
import { apiClient } from '@/lib/api-client'
import { cn } from '@/lib/utils'
import { ORCHESTRATOR_PATH } from '../use-default-model'
import {
  AGENTS_STILL_STOPPED, DISMISS, DONE, KEY_RESULT_LABEL, MOVE_THEM_TOO, MOVE_THEM_TOO_HINT,
  MOVING, SWITCHING, autoNowRunsOn, moreAgents, switchAutoTo,
} from './agent-move-copy'
import type { AgentNotCallable, KeyFollowUpFields, MoveAnswer } from './agent-move-types'
import { agentName, agentsOffered, autoLine, suggestedAutoSwitch } from './key-follow-up-view'
import type { AutoLine, SuggestedAutoSwitch } from './key-follow-up-view'
import { MoveOutcome } from './move-outcome'
import { refreshAgentReads, useMoveAgents } from './use-move-agents'

export interface KeyFollowUpProps {
  /** The key's Save or Test answer (its `auto_move` and `agents_to_move`). */
  answer: KeyFollowUpFields
  /** Drawn as a "Done" button when given: the form or dialog closes on it. */
  onDone?: () => void
}

function AutoLineView({ line }: { line: AutoLine }) {
  const Icon = line.tone === 'done' ? CheckCircle2 : AlertTriangle
  return (
    <p className={cn('flex items-start gap-1.5 text-sm', line.tone === 'problem' && 'text-warning')}
      data-testid="auto-move-line" data-tone={line.tone}>
      <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
      {line.text}
    </p>
  )
}

interface SwitchAutoOfferProps {
  offer: SuggestedAutoSwitch
  providerText: string
  onBusyChange?: (busy: boolean) => void
}

function SwitchAutoOffer({ offer, providerText, onBusyChange }: SwitchAutoOfferProps) {
  const queryClient = useQueryClient()
  const [dismissed, setDismissed] = useState(false)
  const switcher = useMutation<unknown, Error, SuggestedAutoSwitch>({
    mutationFn: (target) => apiClient.put(ORCHESTRATOR_PATH, { llm: { provider: target.provider, model_id: target.model_id } }),
    onMutate: () => onBusyChange?.(true),
    onSettled: () => {
      onBusyChange?.(false)
      refreshAgentReads(queryClient)
    },
  })
  if (dismissed) return null
  if (switcher.isSuccess) {
    return <AutoLineView line={{ text: autoNowRunsOn(offer.model_id, providerText), tone: 'done' }} />
  }
  return (
    <div className="space-y-1.5" data-testid="switch-auto-offer">
      <div className="flex flex-wrap items-center gap-2">
        <Button type="button" size="sm" variant="outline" className="rounded-full" disabled={switcher.isLoading}
          data-testid="switch-auto-button" onClick={() => switcher.mutate(offer)}>
          {switcher.isLoading && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
          {switcher.isLoading ? SWITCHING : switchAutoTo(offer.model_id, providerText)}
        </Button>
        <Button type="button" size="sm" variant="ghost" disabled={switcher.isLoading}
          data-testid="switch-auto-dismiss" onClick={() => setDismissed(true)}>
          {DISMISS}
        </Button>
      </div>
      {switcher.error && (
        <p role="alert" className="text-sm text-destructive" data-testid="switch-auto-error">
          {switcher.error.message}
        </p>
      )}
    </div>
  )
}

interface AgentsOfferProps {
  agents: readonly AgentNotCallable[]
  more: number
  busy: boolean
  outcome: MoveAnswer | undefined
  error: Error | null
  onPress: () => void
}

function AgentsOffer({ agents, more, busy, outcome, error, onPress }: AgentsOfferProps) {
  return (
    <div className="space-y-2" data-testid="agents-to-move">
      <p className="text-sm">{AGENTS_STILL_STOPPED}</p>
      <ul className="list-disc space-y-0.5 pl-5 text-sm text-muted-foreground">
        {agents.map((agent) => (
          <li key={agent.agent_id} data-testid="agent-to-move">
            <span className="text-foreground">{agentName(agent)}</span>: {routeText(agent.model_id, agent.provider_label)}
          </li>
        ))}
      </ul>
      {more > 0 && <p className="text-xs text-muted-foreground" data-testid="agents-to-move-more">{moreAgents(more)}</p>}
      {!outcome && (
        <div className="space-y-1">
          <Button type="button" size="sm" variant="outline" className="rounded-full" disabled={busy} onClick={onPress}>
            {busy && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
            {busy ? MOVING : MOVE_THEM_TOO}
          </Button>
          <p className="text-xs text-muted-foreground">{MOVE_THEM_TOO_HINT}</p>
        </div>
      )}
      {error && <p role="alert" className="text-sm text-destructive" data-testid="move-refusal">{error.message}</p>}
      {outcome && <MoveOutcome answer={outcome} />}
    </div>
  )
}

export function KeyFollowUp({ answer, onDone }: KeyFollowUpProps) {
  const registry = useProviderRegistry()
  const ws = useWorkspaceOptional()
  const move = useMoveAgents()
  const [switchBusy, setSwitchBusy] = useState(false)
  const labelOf = (slug: string) => providerLabel(registry, slug)
  const line = autoLine(answer.auto_move, labelOf)
  const role = ws?.workspace?.role
  const canManageWorkspace = !role || role === 'owner' || role === 'admin'
  const switchOffer = canManageWorkspace ? suggestedAutoSwitch(answer.auto_move) : null
  const agents = agentsOffered(answer)
  const offer = answer.agents_to_move
  if (!line && !switchOffer && agents.length === 0 && !offer?.error) return null
  const press = () => move.mutate({ agentIds: agents.map((agent) => agent.agent_id), to: 'default' })
  return (
    <section className="space-y-3" data-testid="key-follow-up" aria-label={KEY_RESULT_LABEL}>
      {line && <AutoLineView line={line} />}
      {switchOffer && (
        <SwitchAutoOffer offer={switchOffer} providerText={labelOf(switchOffer.provider)} onBusyChange={setSwitchBusy} />
      )}
      {offer?.error && <p className="text-sm text-warning" data-testid="agents-to-move-error">{offer.error}</p>}
      {agents.length > 0 && (
        <AgentsOffer agents={agents} more={offer?.more ?? 0} busy={move.isLoading} outcome={move.data}
          error={move.error} onPress={press} />
      )}
      {onDone && (
        <div className="flex justify-end">
          <Button type="button" onClick={onDone} disabled={move.isLoading || switchBusy}>{DONE}</Button>
        </div>
      )}
    </section>
  )
}
