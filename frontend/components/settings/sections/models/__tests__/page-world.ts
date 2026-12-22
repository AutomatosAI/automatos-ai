/**
 * PRD-315 — a small install for the tests that draw Settings → Models with every card real: five providers a
 * workspace may hold a key for, three of them saved here (Anthropic, Azure, its own model server) and two not
 * (OpenAI, Bedrock), the models from them, the limit, and the install's rows, one per plain row the settings
 * register gives Models. The keys, the switches and Auto's model are answered by models-world.tsx.
 *
 * It also finds a card by its title, opens it, and says whether a thing in it can be reached now.
 */
import type { Mock } from 'vitest'
import { fireEvent, screen } from '@testing-library/react'

import { NO_KEY, answer, group, model } from '@/components/models/__tests__/model-fixtures'
import type { ProviderGroupInfo } from '@/components/models/model-types'
import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { CANNOT_RUN_PATH } from '@/components/settings/models/agents/agent-move-types'
import { LIMIT_PATH } from '@/components/settings/models/limit/limit-types'
import type { LimitRead } from '@/components/settings/models/limit/limit-types'
import { OWN_SERVER_LABEL } from '@/components/settings/own-server/own-server-types'
import { FOLD_BODY_ATTRIBUTE } from '@/components/settings/parts/open-folds'
import { SETTINGS_REGISTER } from '@/components/settings/shell/settings-register'
import type { ProviderRegistry } from '@/hooks/use-provider-registry'
import type { SystemSettingsByCategory } from '@/lib/api/system-settings'
import { routeReads, row, savedKey, spec } from './models-world'
import type { World } from './models-world'

const CATALOG_PATH = '/api/marketplace/llm/catalog'

export const PROVIDERS: ProviderRegistry = {
  edition: 'local',
  providers: [
    spec('openai', 'OpenAI'),
    spec('anthropic', 'Anthropic', { workspace_id_placeholder: 'wrkspc_…' }),
    spec('azure', 'Azure OpenAI', { endpoint_placeholder: 'https://your-resource.example.com' }),
    spec('own_server', OWN_SERVER_LABEL, { kind: 'own', key_optional: true, endpoint_placeholder: 'http://host:port/v1' }),
    spec('bedrock', 'Amazon Bedrock', { endpoint_placeholder: 'eu-west-1', endpoint_form: 'aws_region' }),
    spec('cohere', 'Cohere', { chat: false, byok: false }),
  ],
}

export const KEYS: readonly ApiKeyOut[] = [
  savedKey(1, 'anthropic'),
  { ...savedKey(2, 'azure'), base_url: 'https://resource-one.example.com' },
  { ...savedKey(3, 'own_server'), base_url: 'http://gpu.example:8000/v1' },
]

function closed(provider: string, label: string): ProviderGroupInfo {
  return group({ provider, label, callable: false, who_pays: null, reason: NO_KEY, key_state: null, models_a_key_would_add: 1 })
}

export const GROUPS: readonly ProviderGroupInfo[] = [
  group({ provider: 'anthropic', label: 'Anthropic', model_count: 16 }),
  group({ provider: 'azure', label: 'Azure OpenAI', model_count: 1 }),
  group({ provider: 'own_server', label: OWN_SERVER_LABEL, model_count: 2, who_pays: 'own_server' }),
  closed('openai', 'OpenAI'),
  closed('bedrock', 'Amazon Bedrock'),
]

/** The groups with one provider's facts changed. */
export function withGroup(provider: string, changes: Partial<ProviderGroupInfo>): readonly ProviderGroupInfo[] {
  return GROUPS.map((entry) => (entry.provider === provider ? { ...entry, ...changes } : entry))
}

export const LIMIT_OFF_READ: LimitRead = {
  limited: false, can_change: true, models: [], default: { provider: 'openai', model_id: 'model-a', inside: true },
}

export const LIMIT_ON_READ: LimitRead = {
  ...LIMIT_OFF_READ,
  limited: true,
  models: [{ provider: 'anthropic', provider_label: 'Anthropic', model_id: 'claude-sonnet', display_name: 'Claude Sonnet' }],
}

/** The register's rows that Models draws in its own cards; the advanced ones are the shell's. */
export const PLAIN_ROWS = SETTINGS_REGISTER.filter((entry) => entry.section === 'models' && !entry.advanced)

const ROW_VALUES: Readonly<Record<string, string>> = {
  provider: 'openai', model: 'model-a', temperature: '0.7', max_tokens: '4096', dimensions: '1536', chunk_size: '800',
  rerank_enabled: 'true', rerank_model: 'rerank-a',
}

/** What `GET /api/system-settings/by-category` answers for them, every row at its default. */
export function registerRows(): SystemSettingsByCategory[] {
  const rows = PLAIN_ROWS.map((entry, index) => {
    const value = ROW_VALUES[entry.key] ?? 'a-value'
    return row(100 + index, entry.category, entry.key, value, value, { label: entry.label })
  })
  return Array.from(new Set(rows.map((entry) => entry.category))).map((category) => {
    const settings = rows.filter((entry) => entry.category === category)
    return { category, settings, total_count: settings.length }
  })
}

export interface Page extends World {
  readonly groups?: readonly ProviderGroupInfo[]
  readonly limit?: LimitRead
}

/** Routes every read the page makes through the mocked client; the workspace's keys are KEYS when not given. */
export function routePage(get: Mock, { groups = GROUPS, limit = LIMIT_OFF_READ, ...world }: Page = {}) {
  routeReads(get, { keys: KEYS, installStatus: { anthropic: { configured: true } }, byok: { anthropic: true, azure: true }, ...world })
  const answerKeys = get.getMockImplementation() as (path: string) => Promise<unknown>
  const answers: Readonly<Record<string, unknown>> = {
    [CATALOG_PATH]: {
      ...answer([model({ model_id: 'claude-sonnet', display_name: 'Claude Sonnet' })], [...groups]),
      last_synced: { anthropic: '2026-12-01T10:00:00Z' }, syncable: ['anthropic'],
    },
    [LIMIT_PATH]: limit,
    [CANNOT_RUN_PATH]: { agents: [], total: 0, more: 0, listed_max: 100, running_by_fallback: [], limited: false },
    '/api/keys/providers': PROVIDERS,
    '/api/marketplace/llm/azure/deployments': [],
    '/api/models/azure/deployments': [],
  }
  get.mockImplementation((path: string) => {
    const { pathname } = new URL(path, 'http://core.test')
    return pathname in answers ? Promise.resolve(answers[pathname]) : answerKeys(path)
  })
}

/** Resolves once the page's own reads have answered: the model list, and for the operator the install's rows. */
export async function pageDrawn(isOperator: boolean) {
  await screen.findByTestId('models-last-updated', {}, { timeout: 3000 })
  if (isOperator) await screen.findByTestId('install-card-embeddings', {}, { timeout: 3000 })
}

function headers(): HTMLElement[] {
  return Array.from(document.querySelectorAll<HTMLElement>('h2 > button[aria-expanded]'))
}

/** The titles of the cards that open and close, as drawn. */
export function cardTitles(): string[] {
  return headers().map((header) => header.firstElementChild?.textContent ?? '')
}

/** The header of the card with this title: the button that opens and closes it. */
export function headerOf(title: string): HTMLElement {
  const found = headers().find((header) => header.firstElementChild?.textContent === title)
  if (!found) throw new Error(`no card titled ${title}`)
  return found
}

export function cardOf(title: string): HTMLElement {
  return headerOf(title).closest('section') as HTMLElement
}

export function isOpen(title: string): boolean {
  return headerOf(title).getAttribute('aria-expanded') === 'true'
}

export function press(title: string) {
  fireEvent.click(headerOf(title))
}

/** Drawn, and in no closed card. */
export function inReach(element: HTMLElement | null): boolean {
  return element !== null && element.closest(`[${FOLD_BODY_ATTRIBUTE}][hidden]`) === null
}
