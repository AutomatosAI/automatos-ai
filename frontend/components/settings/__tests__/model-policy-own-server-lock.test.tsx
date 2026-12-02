/**
 * PRD-285 US-303: locked-mode Settings under a lock on the install's own model server.
 *
 * - the policy client keeps `provider_label` and `host`, and a Bedrock answer keeps PRD-284's shape;
 * - the locked notice names "Your own model server", with the host when it is sent and without it
 *   when it is null, and a Bedrock lock's notice reads exactly as before;
 * - nobody can add or replace a model key (Settings → Models' providers, PRD-287, and Platform API
 *   Keys), and the own-server "Models"
 *   button is not offered under the lock;
 * - the tier card and Auto's settings draw the closed model field (PRD-287 US-303), whose read
 *   offers only the lock's models; the card still saves the lock's provider, and the embeddings
 *   provider option `own_server` reads "Your own model server".
 */
import React from 'react'
import { describe, it, expect, vi, beforeAll, beforeEach, afterEach } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Bot } from 'lucide-react'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({
  useWorkspace: () => ({ workspaceId: 'ws-test', loading: false, error: null }),
}))
// The "Models" dialog has its own tests (own-server/__tests__); here only whether its button shows.
vi.mock('../own-server/own-server-models-dialog', () => ({
  OwnServerModelsDialog: () => <button type="button">Models</button>,
}))
// The closed model field has its own tests (components/models/__tests__).
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))
// Radix Select as a native <select>, so options, values and disabled state can be read in jsdom.
vi.mock('@/components/ui/select', () => ({
  Select: ({ value, onValueChange, disabled, children }: any) => {
    const items: Array<{ value: string; label: string }> = []
    let triggerId: string | undefined
    const collect = (node: any) => {
      if (!node) return
      if (Array.isArray(node)) {
        node.forEach(collect)
        return
      }
      if (typeof node === 'object' && node.props) {
        if (node.type?.__selectTrigger) triggerId = node.props.id
        if (node.type?.__selectItem) {
          items.push({ value: node.props.value, label: String(node.props.children ?? node.props.value) })
        }
        collect(node.props.children)
      }
    }
    collect(children)
    return (
      <select
        id={triggerId}
        data-testid={triggerId ? `select-${triggerId}` : 'select'}
        value={value ?? ''}
        disabled={Boolean(disabled)}
        onChange={(e) => onValueChange?.(e.target.value)}
      >
        {items.map((item) => (
          <option key={item.value} value={item.value}>
            {item.label}
          </option>
        ))}
      </select>
    )
  },
  SelectTrigger: Object.assign(({ children }: any) => <>{children}</>, { __selectTrigger: true }),
  SelectValue: () => null,
  SelectContent: ({ children }: any) => <>{children}</>,
  SelectItem: Object.assign(({ children }: any) => <>{children}</>, { __selectItem: true }),
}))

import LLMTierCard from '../LLMTierCard'
import { ApiKeyProviderRow } from '../ApiKeyProviderRow'
import { ApiKeysSettingsTab } from '../ApiKeysSettingsTab'
import { PlatformApiKeysCard } from '../PlatformApiKeysCard'
import { OrchestratorLLMSection } from '../orchestrator-llm-section'
import { PICK_BUTTON, stubPick } from './model-field-stub'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  getModelPolicy,
  lockedProviderName,
  MODEL_POLICY_LOCKED_NOTICE,
  MODEL_POLICY_PATH,
  type ModelPolicy,
} from '@/lib/api/model-policy'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { PROVIDER_REGISTRY_PATH, resetProviderRegistryCache } from '@/hooks/use-provider-registry'

const HOST = 'http://10.0.0.5:8000'
const OWN_SERVER_NOTICE = `${MODEL_POLICY_LOCKED_NOTICE}: Your own model server at ${HOST}`

const LOCKED_OWN_SERVER_POLICY: ModelPolicy = {
  locked: true,
  provider: 'own_server',
  allowed_models: ['llama-3.3-70b-instruct', 'qwen3-32b'],
  default_model: 'llama-3.3-70b-instruct',
  system_model: 'qwen3-32b',
  embedding_model: 'nomic-embed-text',
  provider_label: 'Your own model server',
  host: HOST,
}
const LOCKED_OWN_SERVER_NO_HOST: ModelPolicy = { ...LOCKED_OWN_SERVER_POLICY, host: null }

const LOCKED_BEDROCK_POLICY: ModelPolicy = {
  locked: true,
  provider: 'bedrock',
  allowed_models: ['amazon.nova-lite-v1:0'],
  default_model: 'amazon.nova-lite-v1:0',
  system_model: 'amazon.nova-lite-v1:0',
  embedding_model: 'amazon.titan-embed-text-v2:0',
}

function spec(slug: string, label: string, extra: Record<string, unknown> = {}) {
  return {
    slug, label, kind: 'direct', chat: true, embeddings: false, byok: true, platform_key: true,
    hosts_vendor_models: false, free: false, key_placeholder: 'Paste your API key', docs_url: null,
    terms_note: null, rate_limit_note: null, ...extra,
  }
}

// An edition where a workspace may hold a key for its own server (byok), so the row shows.
const REGISTRY = {
  edition: 'local',
  providers: [
    spec('openai', 'OpenAI'),
    spec('own_server', 'Your own model server', { kind: 'own', free: true, platform_key: false, key_optional: true }),
  ],
}

const OWN_SERVER_KEY = {
  id: 7,
  provider: 'own_server',
  display_name: null,
  masked_key: '',
  is_active: true,
  last_used_at: null,
  usage_count: 0,
  created_at: '2026-12-01T00:00:00Z',
  validation: null,
}
const KEYS = [OWN_SERVER_KEY]
const PLATFORM_STATUS = { platform_keys: {} }
const BYOK_PREFS = { byok_overrides: {} }

function installed(id: number, modelId: string, servingProvider: string) {
  return { id, model_id: modelId, display_name: modelId, provider: servingProvider, serving_provider: servingProvider, context_window: 8192 }
}

const INSTALLED = [
  installed(1, 'llama-3.3-70b-instruct', 'own_server'),
  installed(2, 'gemma-3-27b-it', 'own_server'),
  installed(3, 'anthropic/claude-opus-4.6', 'openrouter'),
]

function setting(category: string, key: string, value: string): SystemSetting {
  return {
    id: key.length,
    category,
    key,
    value,
    value_type: 'string',
    description: null,
    is_sensitive: false,
    is_required: false,
    default_value: value,
    validation_rules: null,
    created_at: '2026-12-01T00:00:00Z',
    updated_at: '2026-12-01T00:00:00Z',
    created_by: 'system',
  }
}

const TIER_SETTINGS = [
  setting('orchestrator_llm', 'provider', 'openrouter'),
  setting('orchestrator_llm', 'model', 'anthropic/claude-opus-4.6'),
]

// Overrides switched on before the lock was set: one for the server, one stale for another provider.
const STALE_BYOK_PREFS = { byok_overrides: { openrouter: true, own_server: true } }

function answer(policy: ModelPolicy, byokPrefs: { byok_overrides: Record<string, boolean> } = BYOK_PREFS) {
  return async (path: string) => {
    if (path === MODEL_POLICY_PATH) return policy
    if (path === PROVIDER_REGISTRY_PATH) return REGISTRY
    if (path === '/api/keys') return KEYS
    if (path === '/api/keys/platform-status') return PLATFORM_STATUS
    if (path === '/api/workspaces/current/byok-preferences') return byokPrefs
    if (path === '/api/marketplace/llm/installed') return INSTALLED
    throw new Error(`unmocked ${path}`)
  }
}

function withQueryClient(node: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return <QueryClientProvider client={qc}>{node}</QueryClientProvider>
}

beforeAll(() => {
  // Radix switches (the key rows) measure themselves.
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
})

beforeEach(() => {
  api.get.mockReset()
  api.post.mockReset()
  api.put.mockReset()
  api.delete.mockReset()
  api.request.mockReset()
  resetModelPolicyCache()
  resetProviderRegistryCache()
})

afterEach(() => {
  cleanup()
})

describe('the policy client under a lock on your own model server', () => {
  it('keeps provider_label and host, and names the server with its host', async () => {
    api.get.mockResolvedValueOnce(LOCKED_OWN_SERVER_POLICY)
    const policy = await getModelPolicy()
    expect(policy).toStrictEqual(LOCKED_OWN_SERVER_POLICY)
    expect(lockedProviderName(policy)).toBe(`Your own model server at ${HOST}`)
    expect(lockedProviderName(LOCKED_OWN_SERVER_NO_HOST)).toBe('Your own model server')
  })

  it('keeps a Bedrock answer in PRD-284 shape, with no name for the notice', async () => {
    api.get.mockResolvedValueOnce(LOCKED_BEDROCK_POLICY)
    const policy = await getModelPolicy()
    expect(policy).toStrictEqual(LOCKED_BEDROCK_POLICY)
    expect(lockedProviderName(policy)).toBeNull()
  })
})

describe('Settings → Models providers under a lock on your own model server', () => {
  it('names the server and its host, offers no add, and no Models button on the server row', async () => {
    api.get.mockImplementation(answer(LOCKED_OWN_SERVER_POLICY))
    render(withQueryClient(<ApiKeysSettingsTab />))

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(OWN_SERVER_NOTICE)
    })
    await waitFor(() => expect(screen.getByTestId('key-none-own_server')).toBeInTheDocument())
    // PRD-287 §4.5: Add key and Replace are each provider's own; under the lock neither is offered.
    expect(screen.queryByRole('button', { name: /add a key for/i })).toBeNull()
    expect(screen.queryByTitle('Replace key')).toBeNull()
    expect(screen.queryByText('OpenAI')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Models' })).toBeNull()
  })

  it('names the server without a host when the host is null', async () => {
    api.get.mockImplementation(answer(LOCKED_OWN_SERVER_NO_HOST))
    render(withQueryClient(<ApiKeysSettingsTab />))

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(
        `${MODEL_POLICY_LOCKED_NOTICE}: Your own model server`,
      )
    })
  })

  it('reads exactly as before under a Bedrock lock', async () => {
    api.get.mockImplementation(answer(LOCKED_BEDROCK_POLICY))
    render(withQueryClient(<ApiKeysSettingsTab />))

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(MODEL_POLICY_LOCKED_NOTICE)
    })
    await waitFor(() => expect(screen.getByTestId('provider-block')).toHaveAttribute('data-provider', 'bedrock'))
    expect(screen.queryByRole('button', { name: /add a key for/i })).toBeNull()
  })
})

describe('switching a stale override off under a lock', () => {
  it('sends only the switched override, so a stale one left on for another provider cannot block it', async () => {
    api.get.mockImplementation(answer(LOCKED_OWN_SERVER_POLICY, STALE_BYOK_PREFS))
    api.put.mockResolvedValue({ status: 'saved' })
    render(withQueryClient(<ApiKeysSettingsTab />))

    const toggle = await screen.findByRole('switch', { name: /use your your own model server key/i })
    await waitFor(() => expect(toggle).toHaveAttribute('aria-checked', 'true'))
    expect(toggle).not.toBeDisabled()
    fireEvent.click(toggle)

    await waitFor(() => {
      expect(api.put).toHaveBeenCalledWith('/api/workspaces/current/byok-preferences', {
        byok_overrides: { own_server: false },
      })
    })
  })
})

describe('the own-server key row', () => {
  function renderRow(locked: boolean) {
    render(
      <ApiKeyProviderRow
        provider={{ value: 'own_server', label: 'Your own model server' }}
        keys={KEYS}
        byokOn={false}
        hasPlatformKey={false}
        testingKeyId={null}
        locked={locked}
        lockedProvider={locked ? 'own_server' : null}
        onToggleByok={vi.fn()}
        onTest={vi.fn()}
        onDelete={vi.fn()}
      />,
    )
  }

  it('offers no Models button and no workload identity under the lock', () => {
    renderRow(true)
    expect(screen.queryByRole('button', { name: 'Models' })).toBeNull()
    expect(screen.getByText("Managed by install policy (the install's own key)")).toBeInTheDocument()
    expect(screen.queryByText(/workload identity/)).toBeNull()
    expect(screen.getByRole('switch', { name: /use your your own model server key/i })).toBeDisabled()
  })

  it('still offers the Models button when the install is not locked', () => {
    renderRow(false)
    expect(screen.getByRole('button', { name: 'Models' })).toBeInTheDocument()
  })
})

describe('Platform API Keys under a lock on your own model server', () => {
  it('names the server and offers no Configure', async () => {
    api.get.mockImplementation(answer(LOCKED_OWN_SERVER_POLICY))
    render(withQueryClient(<PlatformApiKeysCard />))

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(OWN_SERVER_NOTICE)
    })
    expect(screen.queryByRole('button', { name: /configure/i })).toBeNull()
    expect(screen.queryByText('OpenAI')).toBeNull()
  })
})

describe('the tier card under a lock on your own model server', () => {
  it('draws the closed field on the lock\'s provider, and saves the pick with it', async () => {
    api.get.mockRejectedValue(new Error('404'))
    stubPick.current = { model_id: 'qwen3-32b', provider: 'own_server' }
    const onSave = vi.fn()
    render(
      <LLMTierCard
        category="orchestrator_llm"
        title="Auto"
        description="Auto"
        icon={Bot}
        settings={TIER_SETTINGS}
        onSave={onSave}
        onReset={vi.fn()}
        saving={false}
        modelPolicy={LOCKED_OWN_SERVER_POLICY}
      />,
    )

    expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(OWN_SERVER_NOTICE)
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('anthropic/claude-opus-4.6|own_server')
    expect(screen.queryByTestId('select-orchestrator_llm_provider')).toBeNull()
    expect(screen.queryByTestId('select-orchestrator_llm_model')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: PICK_BUTTON }))
    fireEvent.click(screen.getByRole('button', { name: /^save$/i }))
    expect(onSave).toHaveBeenCalledWith({ provider: 'own_server', model: 'qwen3-32b' })
  })

  it('labels own_server "Your own model server" on the embeddings card, and leaves other slugs as they read', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === PROVIDER_REGISTRY_PATH) return REGISTRY
      throw new Error(`unmocked ${path}`)
    })
    render(
      <LLMTierCard
        category="embeddings"
        title="Embeddings"
        description="Vectors"
        icon={Bot}
        settings={[setting('embeddings', 'provider', 'openai'), setting('embeddings', 'model', 'text-embedding-3-small')]}
        onSave={vi.fn()}
        onReset={vi.fn()}
        saving={false}
      />,
    )

    const providerSelect = screen.getByTestId('select-embeddings_provider') as HTMLSelectElement
    const options = Array.from(providerSelect.options).map((o) => [o.value, o.textContent])
    expect(options).toContainEqual(['own_server', 'Your own model server'])
    expect(options).toContainEqual(['openai', 'openai'])
    expect(screen.queryByTestId('model-field')).toBeNull()
    expect(screen.queryByTestId('model-policy-locked-notice')).toBeNull()
  })
})

describe('Auto\'s model under a lock on your own model server', () => {
  const lockedConfig = {
    ...fallbackOrchestratorConfig(),
    llm: {
      provider: 'own_server',
      model_id: 'llama-3.3-70b-instruct',
      temperature: 0.7,
      max_tokens: 4000,
      top_p: 1.0,
      frequency_penalty: 0.0,
      presence_penalty: 0.0,
      stop: null,
      timeout: 180,
    },
  }

  it('draws the closed field for Auto, with the notice and no provider list', async () => {
    api.get.mockImplementation(answer(LOCKED_OWN_SERVER_POLICY))
    render(withQueryClient(
      <OrchestratorLLMSection
        orchConfig={lockedConfig}
        formData={{}}
        saving={false}
        onLLMChange={vi.fn()}
        onLLMPatch={vi.fn()}
        onOrchChange={vi.fn()}
        onInputChange={vi.fn()}
        onSave={vi.fn()}
        onReset={vi.fn()}
      />,
    ))

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(OWN_SERVER_NOTICE)
    })
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('llama-3.3-70b-instruct|own_server')
    expect(screen.queryByText(/free tier/)).toBeNull()
    expect(screen.queryByText('Local Model')).toBeNull()
  })
})
