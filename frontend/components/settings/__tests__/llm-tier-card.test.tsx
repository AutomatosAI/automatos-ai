/**
 * PRD-284 Wave 3 (US-302) — LLMTierCard Bedrock/S3 Vectors options,
 * getModelPolicy() rolling-upgrade safety, and locked-mode Settings UX.
 */
import React from 'react'
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Bot, Database } from 'lucide-react'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn(), put: vi.fn(), delete: vi.fn(), request: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/hooks/use-workspace', () => ({
  useWorkspace: () => ({ workspaceId: 'ws-test', loading: false, error: null }),
}))

// The closed model field has its own tests (components/models/__tests__).
vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))

// Stub Radix Select with a plain native <select> so option lists, values,
// disabled state, and change events are directly inspectable in jsdom.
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

import LLMTierCard, { EMBEDDING_PROVIDER_OPTIONS, VECTOR_STORE_OPTIONS } from '../LLMTierCard'
import { ApiKeysSettingsTab } from '../ApiKeysSettingsTab'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  getModelPolicy,
  MODEL_POLICY_LOCKED_NOTICE,
  MODEL_POLICY_PATH,
  UNLOCKED_MODEL_POLICY,
  type ModelPolicy,
} from '@/lib/api/model-policy'
import { resetModelPolicyCache } from '@/hooks/use-model-policy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { PICK_BUTTON, stubPick } from './model-field-stub'

function setting(category: string, key: string, value: string, valueType = 'string'): SystemSetting {
  return {
    id: key.length,
    category,
    key,
    value,
    value_type: valueType,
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

const LOCKED_BEDROCK_POLICY: ModelPolicy = {
  locked: true,
  provider: 'bedrock',
  allowed_models: [
    'amazon.nova-lite-v1:0',
    'eu.anthropic.claude-haiku-4-5-20251001-v1:0',
  ],
  default_model: 'amazon.nova-lite-v1:0',
  system_model: 'amazon.nova-lite-v1:0',
  embedding_model: 'amazon.titan-embed-text-v2:0',
}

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

describe('getModelPolicy() API client', () => {
  it('reads GET /api/models/policy and normalizes a locked policy', async () => {
    api.get.mockResolvedValueOnce(LOCKED_BEDROCK_POLICY)

    const result = await getModelPolicy()

    expect(api.get).toHaveBeenCalledWith(MODEL_POLICY_PATH)
    expect(result).toEqual(LOCKED_BEDROCK_POLICY)
  })

  it('degrades gracefully to unlocked policy when the endpoint returns 404 or fails', async () => {
    api.get.mockRejectedValueOnce(new Error('404 Not Found'))

    const result = await getModelPolicy()

    expect(result).toEqual(UNLOCKED_MODEL_POLICY)
  })
})

describe('LLMTierCard — Bedrock & S3 Vectors options (US-302)', () => {
  it('includes bedrock in EMBEDDING_PROVIDER_OPTIONS and s3vectors in VECTOR_STORE_OPTIONS', () => {
    expect(EMBEDDING_PROVIDER_OPTIONS).toContain('bedrock')
    expect(VECTOR_STORE_OPTIONS).toContain('s3vectors')
  })

  it('renders bedrock and s3vectors in the embeddings tier dropdowns when unlocked', async () => {
    api.get.mockRejectedValue(new Error('404'))
    const settings = [
      setting('embeddings', 'provider', 'bedrock'),
      setting('embeddings', 'model', 'amazon.titan-embed-text-v2:0'),
      setting('embeddings', 'vector_store_type', 's3vectors'),
    ]

    render(
      <LLMTierCard
        category="embeddings"
        title="Embeddings"
        description="Vector model"
        icon={Database}
        settings={settings}
        onSave={vi.fn()}
        onReset={vi.fn()}
        saving={false}
      />,
    )

    const providerSelect = screen.getByTestId('select-embeddings_provider') as HTMLSelectElement
    const providerOptions = Array.from(providerSelect.options).map((o) => o.value)
    expect(providerOptions).toContain('bedrock')
    expect(providerSelect.disabled).toBe(false)

    // Open Advanced Settings to reveal vector_store_type
    fireEvent.click(screen.getByRole('button', { name: /advanced settings/i }))
    const storeSelect = screen.getByTestId('select-embeddings_vector_store_type') as HTMLSelectElement
    const storeOptions = Array.from(storeSelect.options).map((o) => o.value)
    expect(storeOptions).toContain('s3vectors')
    expect(screen.queryByTestId('model-policy-locked-notice')).toBeNull()
  })
})

describe('LLMTierCard — the stored embedding provider stays visible (PRD-285 D-10)', () => {
  const OFFERED = ['openrouter', 'openai', 'own_server', 'disabled']

  function renderEmbeddings(stored: string) {
    const provider = { ...setting('embeddings', 'provider', stored), validation_rules: { options: OFFERED } }
    const settings = [provider, setting('embeddings', 'model', 'all-MiniLM-L6-v2')]   // one array per render
    render(
      <LLMTierCard
        category="embeddings"
        title="Embeddings"
        description="Vector model"
        icon={Database}
        settings={settings}
        onSave={vi.fn()}
        onReset={vi.fn()}
        saving={false}
      />,
    )
  }

  function selectOf(id: string) {
    return screen.getByTestId(`select-${id}`) as HTMLSelectElement
  }

  it('shows a stored provider the backend no longer offers as an option, so the control is not blank', async () => {
    api.get.mockRejectedValue(new Error('404'))
    renderEmbeddings('huggingface_local')

    await waitFor(() => expect(selectOf('embeddings_provider').value).toBe('huggingface_local'))
    const options = Array.from(selectOf('embeddings_provider').options).map((o) => o.value)
    expect(options).toEqual([...OFFERED, 'huggingface_local'])
  })

  it('adds nothing when the stored provider is offered', async () => {
    api.get.mockRejectedValue(new Error('404'))
    renderEmbeddings('openrouter')

    await waitFor(() => expect(selectOf('embeddings_provider').value).toBe('openrouter'))
    expect(Array.from(selectOf('embeddings_provider').options).map((o) => o.value)).toEqual(OFFERED)
  })
})

describe('LLMTierCard — the install defaults draw the closed field (PRD-287 US-303)', () => {
  it.each([
    ['orchestrator_llm', 'auto'],
    ['system_llm', 'list'],
  ] as const)('%s offers no provider list and no box to type a model id into', async (category, purpose) => {
    api.get.mockRejectedValue(new Error('404'))
    stubPick.current = { model_id: 'anthropic/claude-sonnet-5.5', provider: 'openrouter' }
    const onSave = vi.fn()
    render(
      <LLMTierCard
        category={category}
        title="Default"
        description="Default model"
        icon={Bot}
        settings={[setting(category, 'provider', 'openai'), setting(category, 'model', 'gpt-6.2-sol')]}
        onSave={onSave}
        onReset={vi.fn()}
        saving={false}
        modelPolicy={UNLOCKED_MODEL_POLICY}
      />,
    )

    expect(screen.getByTestId('model-field')).toHaveAttribute('data-purpose', purpose)
    await waitFor(() => expect(screen.getByTestId('model-field-value')).toHaveTextContent('gpt-6.2-sol|openai'))
    expect(screen.queryByTestId(`select-${category}_provider`)).toBeNull()
    expect(document.getElementById(`${category}_model`)).toBeNull()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.queryByText('local')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: PICK_BUTTON }))
    fireEvent.click(screen.getByRole('button', { name: /^save$/i }))
    expect(onSave).toHaveBeenCalledWith({ provider: 'openrouter', model: 'anthropic/claude-sonnet-5.5' })
  })
})

describe('LLMTierCard — locked-mode UX (US-302)', () => {
  it('shows the read-only notice from /api/models/policy and saves a pick on the locked provider', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === MODEL_POLICY_PATH) return LOCKED_BEDROCK_POLICY
      throw new Error(`unmocked ${path}`)
    })
    stubPick.current = { model_id: 'eu.anthropic.claude-haiku-4-5-20251001-v1:0', provider: 'bedrock' }
    const onSave = vi.fn()
    const settings = [
      setting('orchestrator_llm', 'provider', 'bedrock'),
      setting('orchestrator_llm', 'model', 'amazon.nova-lite-v1:0'),
    ]

    render(
      <LLMTierCard
        category="orchestrator_llm"
        title="Platform default for Auto"
        description="Auto model"
        icon={Bot}
        settings={settings}
        onSave={onSave}
        onReset={vi.fn()}
        saving={false}
      />,
    )

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    })
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('amazon.nova-lite-v1:0|bedrock')

    fireEvent.click(screen.getByRole('button', { name: PICK_BUTTON }))
    fireEvent.click(screen.getByRole('button', { name: /^save$/i }))
    expect(onSave).toHaveBeenCalledWith({
      provider: 'bedrock',
      model: 'eu.anthropic.claude-haiku-4-5-20251001-v1:0',
    })
  })

  it('locks embeddings provider and model dropdowns to policy.provider and policy.embedding_model', async () => {
    api.get.mockRejectedValue(new Error('404'))
    const settings = [
      setting('embeddings', 'provider', 'bedrock'),
      setting('embeddings', 'model', 'amazon.titan-embed-text-v2:0'),
    ]

    render(
      <LLMTierCard
        category="embeddings"
        title="Embeddings"
        description="Vector model"
        icon={Database}
        settings={settings}
        onSave={vi.fn()}
        onReset={vi.fn()}
        saving={false}
        modelPolicy={LOCKED_BEDROCK_POLICY}
      />,
    )

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    })

    const providerSelect = screen.getByTestId('select-embeddings_provider') as HTMLSelectElement
    expect(Array.from(providerSelect.options).map((o) => o.value)).toEqual(['bedrock'])
    expect(providerSelect.disabled).toBe(true)

    const modelSelect = screen.getByTestId('select-embeddings_model') as HTMLSelectElement
    expect(Array.from(modelSelect.options).map((o) => o.value)).toEqual(['amazon.titan-embed-text-v2:0'])
    expect(modelSelect.disabled).toBe(true)
  })
})

describe('OrchestratorLLMSection — locked-mode UX (US-302)', () => {
  it('shows the notice and Auto\'s closed field, with no provider list and no Local Model', async () => {
    const { OrchestratorLLMSection } = await import('../orchestrator-llm-section')
    const { fallbackOrchestratorConfig } = await import('../orchestrator-settings-config')
    api.get.mockImplementation(async (path: string) => {
      if (path === MODEL_POLICY_PATH) return LOCKED_BEDROCK_POLICY
      throw new Error(`unmocked ${path}`)
    })

    const lockedConfig = {
      ...fallbackOrchestratorConfig(),
      llm: {
        provider: 'bedrock',
        model_id: 'amazon.nova-lite-v1:0',
        temperature: 0.7,
        max_tokens: 4000,
        top_p: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        stop: null,
        timeout: 180,
      },
    }
    render(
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
    )

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    })
    expect(screen.getByTestId('model-field')).toHaveAttribute('data-purpose', 'auto')
    expect(screen.getByTestId('model-field-value')).toHaveTextContent('amazon.nova-lite-v1:0|bedrock')
    expect(screen.queryByText('Local Model')).toBeNull()
    expect(screen.queryByText('LLM Provider')).toBeNull()
  })
})

describe('ApiKeysSettingsTab — locked-mode BYOK UX (US-302)', () => {
  it('shows locked notice, filters providers to locked provider, and offers no Add key (PRD-287: one per provider)', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === MODEL_POLICY_PATH) return LOCKED_BEDROCK_POLICY
      if (path === '/api/keys') return []
      if (path === '/api/keys/platform-status') return { platform_keys: {} }
      if (path === '/api/workspaces/current/byok-preferences') return { byok_overrides: {} }
      throw new Error(`unmocked ${path}`)
    })

    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={queryClient}>
        <ApiKeysSettingsTab />
      </QueryClientProvider>,
    )

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    })

    await waitFor(() => expect(screen.getByText('AWS Bedrock')).toBeInTheDocument())
    expect(screen.queryByRole('button', { name: /add a key for/i })).toBeNull()
    expect(screen.queryByText('OpenAI')).toBeNull()
  })
})
