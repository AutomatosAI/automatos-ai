/**
 * PRD-315 2.20 — the model an agent runs on, as a person reads it: the id the agent stores without its maker's
 * path ("anthropic/claude-opus-4.6" reads "claude-opus-4.6", as Analytics writes it), or "Default model" when the
 * agent stores none, because it then follows the default. It never guesses a model.
 */
import { shortenModelName } from '@/lib/analytics-usage'

export const DEFAULT_MODEL_NAME = 'Default model'

export function agentModelName(modelId: unknown): string {
  const id = typeof modelId === 'string' ? modelId.trim() : ''
  return id ? shortenModelName(id) : DEFAULT_MODEL_NAME
}
