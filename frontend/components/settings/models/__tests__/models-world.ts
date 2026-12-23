/**
 * PRD-287 US-304 — a small install for the tests of the Models parts outside Settings → Models' own section
 * (All models, Azure's deployments, the key form's follow-up), answered in the wire shapes of the routes they
 * read: the catalogue (`CatalogOut`), the provider registry, the workspace's keys, the "use my key" switches,
 * the model lock, Auto's model and the install's default, the owner's limit (off), the Azure deployments, and
 * the agents that cannot run (none).
 *
 * Anthropic has a working key (list refreshable by a system admin); Azure OpenAI a working key with its
 * endpoint, on the workspace's own key; OpenAI none.
 */
import { answer, group, model } from '@/components/models/__tests__/model-fixtures'
import type { CatalogModel } from '@/components/models/model-types'
import type { CannotRunRead } from '../agents/agent-move-types'

const SONNET = model({ model_id: 'claude-sonnet', display_name: 'Claude Sonnet', is_suggested: true })
const HAIKU = model({ model_id: 'claude-haiku', display_name: 'Claude Haiku' })
const MODELS: readonly CatalogModel[] = [SONNET, HAIKU]

const AZURE_ENDPOINT = 'https://example-resource.openai.azure.com'
const INSTALL_DEFAULT = { provider: 'anthropic', model_id: 'claude-haiku' }

const ANTHROPIC_GROUP = group({ provider: 'anthropic', label: 'Anthropic', model_count: 2 })
const AZURE_GROUP = group({ provider: 'azure', label: 'Azure OpenAI', model_count: 1 })
const OPENAI_GROUP = group({
  provider: 'openai', label: 'OpenAI', callable: false, who_pays: null, key_state: null, model_count: 40,
  reason: { code: 'no_key', message: 'No key for this provider. Add one in Settings.' }, models_a_key_would_add: 40,
})

function spec(slug: string, label: string, extra: Record<string, unknown> = {}) {
  return {
    slug, label, kind: 'direct', chat: true, embeddings: false, byok: true, platform_key: true,
    hosts_vendor_models: false, free: false, key_placeholder: 'Paste your API key', docs_url: null,
    terms_note: null, rate_limit_note: null, ...extra,
  }
}

function key(id: number, provider: string, extra: Record<string, unknown> = {}) {
  return {
    id, provider, display_name: null, masked_key: `sk-...000${id}`, is_active: true, last_used_at: null,
    usage_count: 0, created_at: '2026-12-01T00:00:00Z', check_status: 'works', checked_at: null,
    check_message: null, base_url: null, ...extra,
  }
}

export const DEPLOYMENT = {
  id: 7, model_id: 'prod-gpt', display_name: 'Production GPT', model_family: 'gpt-4o', context_window: 128_000,
}
export const INSTALL_DEPLOYMENT = {
  id: 8, model_id: 'shared-gpt', display_name: 'shared-gpt', model_family: 'gpt-4o-mini', context_window: 128_000,
}

const NOBODY_STOPPED: CannotRunRead = {
  agents: [], total: 0, more: 0, listed_max: 100, running_by_fallback: [], limited: false,
}
const AUTO_MODEL = { provider: 'anthropic', model_id: 'claude-sonnet', follows_install_default: false }

function catalogAnswer(params: URLSearchParams) {
  const term = (params.get('search') ?? '').toLowerCase()
  const models = MODELS.filter((entry) => !term || entry.model_id.includes(term) || entry.display_name.toLowerCase().includes(term))
  return {
    ...answer([...models], [ANTHROPIC_GROUP, AZURE_GROUP, OPENAI_GROUP]),
    providers: { anthropic: 2, azure: 1 },
    last_synced: { anthropic: '2026-12-01T10:00:00Z', azure: null },
    syncable: ['anthropic'],
  }
}

const READS: Readonly<Record<string, () => unknown>> = {
  '/api/keys/providers': () => ({
    edition: 'local', workspace_keys: true,
    providers: [spec('anthropic', 'Anthropic'), spec('azure', 'Azure OpenAI', { endpoint_placeholder: 'https://…' }), spec('openai', 'OpenAI')],
  }),
  '/api/keys': () => [key(1, 'anthropic'), key(2, 'azure', { base_url: AZURE_ENDPOINT })],
  '/api/keys/platform-status': () => ({ platform_keys: {} }),
  '/api/workspaces/current/byok-preferences': () => ({ byok_overrides: { anthropic: true, azure: true } }),
  '/api/models/policy': () => ({
    locked: false, provider: null, allowed_models: [], default_model: null, system_model: null, embedding_model: null,
  }),
  '/api/workspaces/current/orchestrator': () => ({ llm: AUTO_MODEL }),
  '/api/models/platform-default': () => INSTALL_DEFAULT,
  '/api/models/limit/models': () => ({
    limited: false, can_change: true, models: [], default: { provider: 'anthropic', model_id: 'claude-sonnet', inside: false },
  }),
  '/api/marketplace/llm/azure/deployments': () => [DEPLOYMENT],
  '/api/models/azure/deployments': () => [INSTALL_DEPLOYMENT],
}

/** The apiClient double's `get`. */
export function modelsRouteAnswer(path: string): Promise<unknown> {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/marketplace/llm/catalog') return Promise.resolve(catalogAnswer(url.searchParams))
  if (url.pathname === '/api/models/agents/cannot-run') return Promise.resolve(NOBODY_STOPPED)
  const read = READS[url.pathname]
  return read ? Promise.resolve(read()) : Promise.reject(new Error(`unexpected ${path}`))
}
