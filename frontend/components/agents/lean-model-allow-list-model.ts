/**
 * PRD-287 D15 (US-408), PRD-274 — the pure half of a lean agent's allowed models: what
 * `configuration.model_allow_list` holds and what its settings show. Nothing here fetches or renders.
 *
 * The list is the models a product's request may name for a turn (`model` on `POST /api/chat`,
 * `consumers/chatbot/lean_request.py`); each must also be on the server key's own list. Absent or
 * empty, every turn answers on the agent's own model. The backend refuses any entry that is not a
 * `{ provider, model_id }` pair (`allow_list_errors`).
 */
import type { ModelRoute } from '@/components/models/model-types'

export const MODEL_ALLOW_LIST_LABEL = 'Models a product may ask for'

export const MODEL_ALLOW_LIST_HELP =
  "A product's request through its server key may name one of these models for a turn. The model must also be on that key's own list."

export const MODEL_ALLOW_LIST_EMPTY = 'None: every turn answers on the agent’s own model.'

function text(value: unknown): string {
  return typeof value === 'string' ? value.trim() : ''
}

function asRoute(entry: unknown): ModelRoute[] {
  const src = (entry ?? {}) as Record<string, unknown>
  const provider = text(src.provider)
  const modelId = text(src.model_id)
  return provider && modelId ? [{ provider, model_id: modelId }] : []
}

/**
 * A form value read as the person's list: an array kept (entries that are not a pair dropped), anything
 * else not picked, so an untouched agent saves nothing. Pure.
 */
export function allowListPick(value: unknown): ModelRoute[] | undefined {
  return Array.isArray(value) ? value.flatMap(asRoute) : undefined
}

/** The saved agent's list (`GET /api/agents/{id}` → `configuration.model_allow_list`); empty when none. Pure. */
export function savedAllowList(detail: unknown): ModelRoute[] {
  const src = (detail ?? {}) as Record<string, unknown>
  const configuration = (src.configuration ?? {}) as Record<string, unknown>
  return allowListPick(configuration.model_allow_list) ?? []
}
