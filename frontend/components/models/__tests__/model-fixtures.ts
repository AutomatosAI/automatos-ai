/**
 * PRD-287 US-302 — catalogue rows and answers in the wire shape of `GET /api/marketplace/llm/catalog`
 * (`orchestrator/api/llm_marketplace.py`), for the model popup's tests.
 */
import type { CatalogAnswer, CatalogModel, ProviderGroupInfo } from '../model-types'

let nextId = 1

export function model(overrides: Partial<CatalogModel> & Pick<CatalogModel, 'model_id'>): CatalogModel {
  const serving = overrides.serving_provider ?? 'anthropic'
  const label = overrides.serving_provider_label ?? (serving === 'openrouter' ? 'OpenRouter' : 'Anthropic')
  const name = overrides.display_name ?? overrides.model_id
  nextId += 1
  return {
    id: nextId,
    provider: serving,
    vendor: overrides.provider ?? serving,
    serving_provider: serving,
    serving_provider_label: label,
    route_label: `${name} · ${label}`,
    display_name: name,
    model_family: null,
    description: null,
    context_window: 200_000,
    max_output_tokens: 8_000,
    input_cost_per_1k: 0.003,
    output_cost_per_1k: 0.015,
    is_free: false,
    price_known: true,
    supports_functions: true,
    supports_vision: true,
    status: 'active',
    is_suggested: false,
    input_modalities: ['text', 'image'],
    supports_json_mode: true,
    supports_reasoning: null,
    callable: true,
    who_pays: 'own_key',
    choosable: true,
    not_choosable_reason: null,
    note: null,
    ...overrides,
  }
}

export function group(overrides: Partial<ProviderGroupInfo> & Pick<ProviderGroupInfo, 'provider' | 'label'>): ProviderGroupInfo {
  return {
    callable: true,
    who_pays: 'own_key',
    reason: null,
    key_state: 'works',
    model_count: 1,
    models_a_key_would_add: 0,
    ...overrides,
  }
}

export const NO_KEY = { code: 'no_key', message: 'No key for this provider. Add one in Settings.' }

export const ANTHROPIC = group({ provider: 'anthropic', label: 'Anthropic', model_count: 2 })
export const OPENAI_CLOSED = group({
  provider: 'openai', label: 'OpenAI', callable: false, who_pays: null, reason: NO_KEY, key_state: null,
  model_count: 40, models_a_key_would_add: 40,
})

export function answer(models: CatalogModel[], groups: ProviderGroupInfo[] | null, total = models.length): CatalogAnswer {
  return { models, total, provider_labels: {}, provider_groups: groups }
}
