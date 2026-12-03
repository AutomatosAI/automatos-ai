/**
 * PRD-287 US-302 — a small install for the model popup's tests, answered in the wire shapes of
 * `GET /api/marketplace/llm/catalog` and `GET /api/keys/providers`. Anthropic has a working key;
 * OpenAI has none until a test saves one. Each test sets what it needs with `setWorld`.
 */
import { CATALOG_PAGE_SIZE } from '../catalog-query'
import type { CatalogAnswer, CatalogModel } from '../model-types'
import { ANTHROPIC, NO_KEY, OPENAI_CLOSED, answer, group, model } from './model-fixtures'

export const SONNET = model({ model_id: 'claude-sonnet', display_name: 'Claude Sonnet', is_suggested: true })
export const HAIKU = model({ model_id: 'claude-haiku', display_name: 'Claude Haiku' })
export const QUARANTINED = model({
  model_id: 'claude-old', display_name: 'Claude Old', choosable: false,
  not_choosable_reason: { code: 'quarantined', message: 'This model is quarantined in this workspace.' },
})
export const NO_TOOLS = model({
  model_id: 'claude-plain', display_name: 'Claude Plain', supports_functions: false,
  note: { code: 'no_tool_calling', message: 'This model does not do tool calling, so it cannot use an agent’s tools.' },
})
const GPT_CLOSED = model({
  model_id: 'gpt-x', display_name: 'GPT X', serving_provider: 'openai', serving_provider_label: 'OpenAI',
  callable: false, who_pays: null, choosable: false, not_choosable_reason: NO_KEY,
})
const GPT_OPEN = { ...GPT_CLOSED, callable: true, who_pays: 'own_key', choosable: true, not_choosable_reason: null }
const OPENAI_OPEN = group({ provider: 'openai', label: 'OpenAI', model_count: 40 })

export const BULK_TOTAL = 130

export interface World {
  locked: boolean
  openaiKey: boolean
  bulk: boolean
  workspaceKeys: boolean
  /** The workspace is limited to its chosen models: the list's answers say so (US-401). */
  limited: boolean
  /** What the field's own lookup (`limit=200`) answers; null: the popup's list. */
  lookup: CatalogAnswer | null
}

const START: World = { locked: false, openaiKey: false, bulk: false, workspaceKeys: true, limited: false, lookup: null }
let state: World = START

export function setWorld(changes: Partial<World>): void {
  state = { ...START, ...changes }
}

export function keySaved(): void {
  state = { ...state, openaiKey: true }
}

export const REGISTRY_SPEC = {
  slug: 'openai', label: 'OpenAI', kind: 'direct', chat: true, embeddings: false, byok: true, platform_key: true,
  hosts_vendor_models: false, free: false, key_placeholder: 'sk-…', docs_url: null, terms_note: null, rate_limit_note: null,
}

function bulkPage(offset: number): CatalogAnswer {
  const count = Math.min(CATALOG_PAGE_SIZE, BULK_TOTAL - offset)
  const models: CatalogModel[] = Array.from({ length: count }, (_, index) => model({ model_id: `bulk-${offset + index}` }))
  return answer(models, [ANTHROPIC], BULK_TOTAL)
}

function listAnswer(params: URLSearchParams): CatalogAnswer {
  if (state.locked) return answer([SONNET, HAIKU], null)
  if (state.bulk) return bulkPage(Number(params.get('offset') ?? '0'))
  const term = (params.get('search') ?? '').toLowerCase()
  const all = [SONNET, HAIKU, QUARANTINED, ...(params.get('include_no_tools') ? [NO_TOOLS] : []),
    state.openaiKey ? GPT_OPEN : GPT_CLOSED]
  const models = all.filter((entry) => !term || entry.display_name.toLowerCase().includes(term))
  return answer(models, [ANTHROPIC, state.openaiKey ? OPENAI_OPEN : OPENAI_CLOSED])
}

/** The apiClient double's `get`. */
export function routeAnswer(path: string): Promise<unknown> {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/keys/providers') {
    return Promise.resolve({ edition: 'local', workspace_keys: state.workspaceKeys, providers: [REGISTRY_SPEC] })
  }
  if (url.pathname === '/api/marketplace/llm/catalog') {
    const lookup = url.searchParams.get('limit') === '200' ? state.lookup : null
    return Promise.resolve(lookup ?? { ...listAnswer(url.searchParams), limited: state.limited })
  }
  return Promise.reject(new Error(`unexpected ${path}`))
}

/** The catalogue requests the double received, as their parameters. */
export function catalogRequests(calls: ReadonlyArray<ReadonlyArray<unknown>>): URLSearchParams[] {
  return calls
    .map(([path]) => new URL(String(path), 'http://core.test'))
    .filter((url) => url.pathname === '/api/marketplace/llm/catalog')
    .map((url) => url.searchParams)
}

export const SAVED_KEY = {
  id: 9, provider: 'openai', display_name: null, masked_key: 'sk-...0001', is_active: true, last_used_at: null,
  usage_count: 0, created_at: '2026-12-02T00:00:00Z',
  validation: { valid: true, message: 'API key is valid', tested_at: '2026-12-02T00:00:00Z' },
}
