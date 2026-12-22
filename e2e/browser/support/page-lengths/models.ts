import type { Page } from '@playwright/test'
import { answerRead, changeRead, objectAt, type JsonObject } from './answers'
import { hoursFromNow, many } from './sample'

// PRD-315 section 6: a workspace with four usable providers and 500 models, for Settings > Models.
// The provider list (12) and the model policy are the real backend's. Sampled here are the saved keys,
// which keys the install holds, the catalogue (`CatalogOut`, orchestrator/api/llm_marketplace.py) and
// the agents that cannot run, which are none because the providers they use are open.

const OWN_KEY = 'own_key'
const INSTALL_KEY = 'install_key'
const PER_PAGE_DEFAULT = 60
const LAST_READ = hoursFromNow(-20)
const KEY_SAVED = hoursFromNow(-24 * 19)

interface ProviderSample {
  readonly provider: string
  readonly label: string
  readonly models: number
  /** Who pays for a call; null while the workspace cannot call it. */
  readonly whoPays: typeof OWN_KEY | typeof INSTALL_KEY | null
}

/** The chat providers of the catalogue: four the workspace can call, and 500 models in all. */
const PROVIDERS: readonly ProviderSample[] = [
  { provider: 'openai', label: 'OpenAI', models: 40, whoPays: INSTALL_KEY },
  { provider: 'anthropic', label: 'Anthropic', models: 12, whoPays: OWN_KEY },
  { provider: 'google', label: 'Google', models: 30, whoPays: INSTALL_KEY },
  { provider: 'openrouter', label: 'OpenRouter', models: 380, whoPays: OWN_KEY },
  { provider: 'nvidia', label: 'NVIDIA', models: 20, whoPays: null },
  { provider: 'deepseek', label: 'DeepSeek', models: 3, whoPays: null },
  { provider: 'azure', label: 'Azure OpenAI (Microsoft Foundry)', models: 0, whoPays: null },
  { provider: 'bedrock', label: 'AWS Bedrock', models: 8, whoPays: null },
  { provider: 'grok', label: 'Grok / xAI', models: 4, whoPays: null },
  { provider: 'huggingface', label: 'HuggingFace', models: 3, whoPays: null },
  { provider: 'own_server', label: 'Your own model server', models: 0, whoPays: null },
]

/** A provider with no key of any kind, for the link that opens its card. */
export const PROVIDER_WITH_NO_KEY = 'deepseek'
/** A provider this workspace has its own key for: its card is one of the page's own. */
export const PROVIDER_WITH_A_KEY = 'anthropic'

const NO_KEY = { code: 'no_key', message: 'No key for this provider. Add one in Settings.' } as const

interface CatalogRow extends JsonObject {
  readonly serving_provider: string
  readonly display_name: string
  readonly callable: boolean
}

function catalogRow(sample: ProviderSample, id: number, place: number): CatalogRow {
  const name = `${sample.label} sample ${place + 1}`
  const callable = sample.whoPays !== null
  return {
    id, provider: sample.provider, vendor: sample.provider, serving_provider: sample.provider,
    serving_provider_label: sample.label, route_label: `${name} · ${sample.label}`,
    model_id: `sample-${sample.provider}-${place + 1}`, display_name: name, model_family: null, description: null,
    context_window: 200_000, max_output_tokens: 8_000, input_cost_per_1k: 0.003, output_cost_per_1k: 0.015,
    is_free: false, price_known: true, price_tier: 'mid', supports_functions: true, supports_vision: place % 2 === 0,
    supports_streaming: true, status: 'active', sourcing: 'direct', category: null, tags: [], is_default: false,
    is_suggested: place === 0, requires_plan: null, key_available: callable, terms_note: null, rate_limit_note: null,
    input_modalities: ['text'], supports_json_mode: true, supports_reasoning: null, takes_thinking_level: false,
    callable, who_pays: sample.whoPays, choosable: callable, not_choosable_reason: callable ? null : NO_KEY,
    note: null, served_by: null,
  }
}

/** Every model, provider by provider, each with its own id. */
const CATALOG: readonly CatalogRow[] = PROVIDERS.flatMap((sample, index) => {
  const before = PROVIDERS.slice(0, index).reduce((sum, earlier) => sum + earlier.models, 0)
  return many(sample.models, (place) => catalogRow(sample, before + place + 1, place))
})

const PROVIDER_GROUPS = PROVIDERS.map((sample) => ({
  provider: sample.provider,
  label: sample.label,
  callable: sample.whoPays !== null,
  who_pays: sample.whoPays,
  reason: sample.whoPays === null ? NO_KEY : null,
  key_state: sample.whoPays === OWN_KEY ? 'works' : null,
  model_count: sample.models,
  models_a_key_would_add: sample.whoPays === null ? sample.models : 0,
  region: null,
}))

const MODEL_COUNTS = Object.fromEntries(PROVIDERS.map((sample) => [sample.provider, sample.models]))
const LIST_READ_AT = Object.fromEntries(PROVIDERS.map((sample) => [sample.provider, sample.models > 0 ? LAST_READ : null]))

/** One page of the catalogue, for the search, the provider and the page the address asks for. */
function catalogAnswer(url: URL): JsonObject {
  const asked = url.searchParams
  const search = (asked.get('search') ?? '').toLowerCase()
  const provider = asked.get('provider')
  const callableOnly = asked.get('callable_only') === 'true'
  const found = CATALOG.filter((row) => (
    (!provider || row.serving_provider === provider)
    && (!callableOnly || row.callable)
    && `${row.display_name} ${String(row.model_id)}`.toLowerCase().includes(search)
  ))
  const offset = Number(asked.get('offset') ?? 0)
  const limit = Number(asked.get('limit') ?? PER_PAGE_DEFAULT)
  return {
    models: found.slice(offset, offset + limit),
    total: found.length,
    providers: MODEL_COUNTS,
    provider_labels: Object.fromEntries(PROVIDERS.map((sample) => [sample.provider, sample.label])),
    vendors: MODEL_COUNTS,
    last_synced: LIST_READ_AT,
    syncable: PROVIDERS.filter((sample) => sample.models > 0).map((sample) => sample.provider),
    provider_groups: PROVIDER_GROUPS,
    limited: false,
  }
}

/** `ApiKeyOut` (orchestrator/api/user_api_keys.py): the masked key is dots alone. */
function savedKey(id: number, provider: string): JsonObject {
  return {
    id, provider, display_name: null, masked_key: '••••', is_active: true, last_used_at: hoursFromNow(-1), usage_count: 12,
    created_at: KEY_SAVED, validation: null, check_status: 'works', checked_at: LAST_READ, check_message: null,
    base_url: null, set_at: KEY_SAVED, set_by_name: 'Sample owner', auto_move: null, agents_to_move: null,
  }
}

const OWN_KEY_PROVIDERS = PROVIDERS.filter((sample) => sample.whoPays === OWN_KEY).map((sample) => sample.provider)
const INSTALL_KEY_PROVIDERS = PROVIDERS.filter((sample) => sample.whoPays === INSTALL_KEY).map((sample) => sample.provider)

/** Auto runs on the first model of the workspace's own key, so its card names a model the catalogue has. */
const AUTO_MODEL = {
  provider: PROVIDER_WITH_A_KEY, model_id: `sample-${PROVIDER_WITH_A_KEY}-1`, follows_install_default: false,
} as const

/** Puts Auto on a model of the sample catalogue; every other setting of Auto's is the real backend's. */
async function answerAutosModel(page: Page): Promise<void> {
  await changeRead(page, '/api/workspaces/current/orchestrator', (answer) => ({
    ...answer,
    llm: { ...objectAt(answer, 'llm'), ...AUTO_MODEL },
  }))
}

/** The catalogue and the keys behind it: any page with a model picker reads them. */
export async function answerModels(page: Page): Promise<void> {
  await answerRead(page, '/api/marketplace/llm/catalog', catalogAnswer)
  await answerRead(page, '/api/keys', OWN_KEY_PROVIDERS.map((provider, index) => savedKey(index + 1, provider)))
  await answerRead(page, '/api/keys/platform-status', {
    platform_keys: Object.fromEntries(PROVIDERS.map((sample) => [
      sample.provider, { configured: INSTALL_KEY_PROVIDERS.includes(sample.provider) },
    ])),
  })
  await answerRead(page, '/api/workspaces/current/byok-preferences', {
    byok_overrides: Object.fromEntries(OWN_KEY_PROVIDERS.map((provider) => [provider, true])),
  })
  await answerRead(page, '/api/models/agents/cannot-run', {
    agents: [], total: 0, more: 0, listed_max: 100, running_by_fallback: [], limited: false,
  })
  await answerAutosModel(page)
}
