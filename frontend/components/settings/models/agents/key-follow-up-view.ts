/**
 * PRD-287 §4.6 (R13 to R16) — what a key's Save or Test answer has to say, the same wherever a key is saved:
 *
 * - Auto moved (`auto_move.moved`): "Auto now runs on <model> (<provider>).";
 * - Auto still cannot run and was not moved (`no_suggested_model`, `refused`, `failed`): the answer's own
 *   `reason` ("Auto still needs a model: …");
 * - nothing for `auto_can_run`, `no_auto`, an unknown code or no `auto_move`;
 * - the agents whose model still cannot be called (`agents_to_move`), offered to "Move them too", or the
 *   answer's `error` when they could not be listed.
 */
import type { AgentNotCallable, AutoMove, KeyFollowUpFields } from './agent-move-types'
import { AUTO_NAME, autoNowRunsOn } from './agent-move-copy'

/** The codes for an Auto that still cannot run after the key: the answer's reason is shown. */
export const AUTO_STILL_STOPPED: ReadonlySet<string> = new Set(['no_suggested_model', 'refused', 'failed'])

export type AutoLineTone = 'done' | 'problem'

export interface AutoLine {
  text: string
  tone: AutoLineTone
}

/** The line about Auto, or null when there is nothing to say. `labelOf` names a provider by its slug. */
export function autoLine(move: AutoMove | null | undefined, labelOf: (slug: string) => string): AutoLine | null {
  if (!move) return null
  if (move.moved && move.model_id) {
    return { text: autoNowRunsOn(move.model_id, labelOf(move.provider ?? '')), tone: 'done' }
  }
  if (!move.moved && AUTO_STILL_STOPPED.has(move.code) && move.reason) return { text: move.reason, tone: 'problem' }
  return null
}

/** The agents offered to "Move them too" (never Auto: the server leaves it out; filtered again to be sure). */
export function agentsOffered(answer: KeyFollowUpFields | null | undefined): AgentNotCallable[] {
  return (answer?.agents_to_move?.agents ?? []).filter((agent) => !agent.is_auto)
}

export interface SuggestedAutoSwitch {
  provider: string
  model_id: string
}

/** Validated 1-click Auto switch offer carried on `auto_can_run` (PRD-322 D6), or null. */
export function suggestedAutoSwitch(move: AutoMove | null | undefined): SuggestedAutoSwitch | null {
  if (!move || move.moved || move.code !== 'auto_can_run') return null
  const provider = move.suggested_provider?.trim()
  const modelId = move.suggested_model_id?.trim()
  if (!provider || !modelId) return null
  return { provider, model_id: modelId }
}

/** True when the answer has something to show: the person reads it before the form closes. */
export function hasFollowUp(answer: KeyFollowUpFields | null | undefined): boolean {
  if (!answer) return false
  if (autoLine(answer.auto_move, (slug) => slug) !== null) return true
  if (suggestedAutoSwitch(answer.auto_move) !== null) return true
  return agentsOffered(answer).length > 0 || Boolean(answer.agents_to_move?.error)
}

/** An agent's name as the screens show it: Auto by its own name. */
export function agentName(agent: { name: string; is_auto?: boolean }): string {
  return agent.is_auto ? AUTO_NAME : agent.name
}
