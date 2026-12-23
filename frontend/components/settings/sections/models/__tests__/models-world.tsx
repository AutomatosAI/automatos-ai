/**
 * The answers Settings → Models' tests read: the workspace's keys, its "use my key" switches, the model policy
 * with why each control is locked, whether the install holds each key, the model Auto runs on, the provider
 * registry and the install's model rows. Each test file mocks the modules itself; this file builds the data,
 * routes the reads and draws the section, its cards closed as they start (`renderModels`) or all open
 * (`openModels`). The install's default model is openai / model-a (each file's `fetchPlatformDefaultRoute` mock
 * answers it).
 */
import type { ReactNode } from 'react'
import type { Mock } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'

import type { ApiKeyOut } from '@/components/settings/api-keys-types'
import { OPEN_ALL } from '@/components/settings/parts/parts-copy'
import type { ProviderRegistry, ProviderSpec } from '@/hooks/use-provider-registry'
import type { ModelPolicy, ModelPolicyControl } from '@/lib/api/model-policy'
import type { SystemSetting } from '@/lib/api/system-settings'
import { ModelsSection } from '../models-section'

export const SETTER = 'Workspace Owner'
const SET_AT = '2026-12-05T09:30:00+00:00'
export const KEPT_REASON = 'This install keeps model keys to itself. Ask the operator.'
export const MODEL_LOCK_REASON = 'This install runs every model through one provider.'

export function spec(slug: string, label: string, over: Partial<ProviderSpec> = {}): ProviderSpec {
  return {
    slug, label, kind: 'direct', chat: true, embeddings: false, byok: true, platform_key: true,
    hosts_vendor_models: false, free: false, key_placeholder: 'Paste the key', docs_url: null, terms_note: null,
    rate_limit_note: null, ...over,
  }
}

export const REGISTRY: ProviderRegistry = {
  edition: 'local',
  providers: [
    spec('openai', 'OpenAI'),
    spec('anthropic', 'Anthropic'),
    spec('cohere', 'Cohere', { chat: false, byok: false }),
  ],
}

export function savedKey(id: number, provider: string): ApiKeyOut {
  return {
    id, provider, display_name: null, masked_key: '', is_active: true, last_used_at: null, usage_count: 0,
    created_at: SET_AT, validation: null, base_url: null, set_at: SET_AT, set_by_name: SETTER,
  } as ApiKeyOut
}

const CONTROLS: readonly ModelPolicyControl[] = ['provider', 'model', 'embeddings', 'install_keys', 'workspace_keys', 'use_own_key']

/** The policy: every control open, but those named, each locked with its reason. */
export function policy(locks: Partial<Record<ModelPolicyControl, string>> = {}): ModelPolicy {
  const controls = Object.fromEntries(CONTROLS.map((control) => [
    control, { locked: locks[control] !== undefined, reason: locks[control] ?? null },
  ]))
  return {
    locked: false, provider: null, workspace_keys_allowed: locks.workspace_keys === undefined, controls,
  } as unknown as ModelPolicy
}

export interface RowFacts {
  readonly source?: 'default' | 'here' | 'environment'
  readonly locked?: boolean
  readonly label?: string
  readonly valueType?: string
}

export function row(id: number, category: string, key: string, value: string, fallback: string, facts: RowFacts = {}): SystemSetting {
  return {
    id, category, key, value, value_type: facts.valueType ?? 'string', description: null, is_sensitive: false,
    is_required: false, default_value: fallback, validation_rules: null, created_at: SET_AT, updated_at: SET_AT,
    created_by: 'seed', source: facts.source ?? 'default', locked: facts.locked ?? false, label: facts.label ?? key,
    help: null, set_at: null, set_by_name: null, is_set: true,
  } as SystemSetting
}

/** The install's rows: Auto's max tokens set here, the system model's temperature held by the environment. */
export const INSTALL_ROWS = [
  {
    category: 'orchestrator_llm',
    settings: [
      row(11, 'orchestrator_llm', 'provider', 'openai', 'openai'),
      row(12, 'orchestrator_llm', 'model', 'model-a', 'model-a'),
      row(13, 'orchestrator_llm', 'temperature', '0.7', '0.7', { label: 'Temperature', valueType: 'float' }),
      row(14, 'orchestrator_llm', 'max_tokens', '4096', '2048', { source: 'here', label: 'Max tokens', valueType: 'int' }),
    ],
  },
  {
    category: 'system_llm',
    settings: [
      row(21, 'system_llm', 'provider', 'openai', 'openai'),
      row(22, 'system_llm', 'model', 'model-b', 'model-b'),
      row(23, 'system_llm', 'temperature', '0.2', '0.5', { source: 'environment', locked: true, label: 'Temperature' }),
    ],
  },
  {
    category: 'embeddings',
    settings: [
      row(31, 'embeddings', 'provider', 'openai', 'openai', { label: 'Embeddings provider' }),
      row(32, 'embeddings', 'rerank_enabled', 'true', 'true', { label: 'Reranking' }),
    ],
  },
].map((entry) => ({ ...entry, total_count: entry.settings.length }))

/** The model Auto runs on, as `GET /api/workspaces/current/orchestrator` answers its `llm` block. */
export interface AutoLlm {
  readonly provider: string
  readonly model_id: string
  readonly follows_install_default: boolean
}

type RowsByCategory = typeof INSTALL_ROWS

/** A copy of the install's rows with the named row changed; the shared rows are never changed. */
export function withRow(rows: RowsByCategory, category: string, key: string, changes: Partial<SystemSetting>): RowsByCategory {
  return rows.map((entry) => (entry.category !== category ? entry : {
    ...entry, settings: entry.settings.map((setting) => (setting.key === key ? { ...setting, ...changes } : setting)),
  }))
}

/** A copy of the install's rows with rows added to a category. */
export function withRows(rows: RowsByCategory, category: string, added: readonly SystemSetting[]): RowsByCategory {
  return rows.map((entry) => (entry.category !== category ? entry : {
    ...entry, settings: [...entry.settings, ...added], total_count: entry.settings.length + added.length,
  }))
}

export interface World {
  readonly keys?: readonly ApiKeyOut[] | Error
  readonly policy?: ModelPolicy
  readonly installStatus?: Record<string, { configured: boolean }> | Error
  /** The workspace's "use my key" switches. */
  readonly byok?: Readonly<Record<string, boolean>>
  /** Auto's model; the install's default (openai, model-a) and following it when not given. */
  readonly autoLlm?: AutoLlm
}

/** Routes every read the section makes through the mocked client. */
export function routeReads(get: Mock, world: World = {}) {
  const answers: Record<string, unknown> = {
    '/api/keys': world.keys ?? [],
    '/api/workspaces/current/byok-preferences': { byok_overrides: world.byok ?? {} },
    '/api/keys/platform-status': world.installStatus ?? { platform_keys: { openai: { configured: true } } },
    '/api/workspaces/current/orchestrator': {
      llm: world.autoLlm ?? { provider: 'openai', model_id: 'model-a', follows_install_default: true },
    },
  }
  if (world.installStatus && !(world.installStatus instanceof Error)) {
    answers['/api/keys/platform-status'] = { platform_keys: world.installStatus }
  }
  get.mockImplementation((path: string) => {
    const answer = answers[path]
    return answer instanceof Error ? Promise.reject(answer) : Promise.resolve(answer)
  })
}

/** A refusal as apiClient throws it: the status, and the parsed body with its detail. */
export function refusal(status: number, detail: string): Error {
  return Object.assign(new Error(detail), { status, body: { detail } })
}

export function renderModels(isOperator: boolean, readOnly = false, extra: ReactNode = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <ModelsSection isOperator={isOperator} readOnly={readOnly} />
      {extra}
    </QueryClientProvider>,
  )
}

/** The section with every card open (PRD-315 1.1: they start closed), for a test about what is inside them. */
export async function openModels(isOperator: boolean, readOnly = false, extra: ReactNode = null) {
  const view = renderModels(isOperator, readOnly, extra)
  fireEvent.click(await screen.findByText(OPEN_ALL, {}, { timeout: 3000 }))
  return view
}

/** The buttons that change something, without the ones that only open and close a card. */
export function actionButtons(inside: HTMLElement): HTMLElement[] {
  return within(inside).queryAllByRole('button').filter((button) => !button.hasAttribute('aria-expanded'))
}
