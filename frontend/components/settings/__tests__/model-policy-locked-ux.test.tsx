/**
 * PRD-284 Wave 3 review follow-up tests:
 * - canonicalProvider() alias normalization
 * - useModelPolicy() retry after transient 401/error (no cache poisoning)
 * - LLMTierCard stale/alias provider & embedding normalization on render + save
 * - OrchestratorLLMSection pinned-different-provider recovery + atomic save + aws_bedrock alias
 * - ApiKeyProviderRow locked workload-identity badge & disabled controls
 * - PlatformApiKeysCard locked vs unlocked UX
 * - ReportNoteSection enterprise vs local edition copy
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
import { PlatformApiKeysCard } from '../PlatformApiKeysCard'
import { OrchestratorLLMSection, useOrchestratorModelOptions } from '../orchestrator-llm-section'
import { useLLMSave, useOrchestratorConfig } from '../use-orchestrator-settings'
import { fallbackOrchestratorConfig } from '../orchestrator-settings-config'
import type { SystemSetting } from '@/lib/api/system-settings'
import {
  canonicalProvider,
  MODEL_DISALLOWED_NOTICE,
  MODEL_POLICY_LOCKED_NOTICE,
  MODEL_POLICY_PATH,
  type ModelPolicy,
} from '@/lib/api/model-policy'
import { resetModelPolicyCache, useModelPolicy } from '@/hooks/use-model-policy'
import { resetProviderRegistryCache } from '@/hooks/use-provider-registry'
import { ENTERPRISE_REVIEW_NOTE, LOCAL_REVIEW_NOTE } from '@/components/admin/themes/review-words'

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

describe('canonicalProvider()', () => {
  it('normalizes legacy aliases, whitespace, and casing', () => {
    expect(canonicalProvider('  AWS_Bedrock ')).toBe('bedrock')
    expect(canonicalProvider('azure_openai')).toBe('azure')
    expect(canonicalProvider('x-ai')).toBe('grok')
    expect(canonicalProvider('XAI')).toBe('grok')
    expect(canonicalProvider('OpenRouter')).toBe('openrouter')
    expect(canonicalProvider(null)).toBe('')
  })
})

describe('useModelPolicy() retry without cache poisoning', () => {
  function PolicyProbe() {
    const policy = useModelPolicy()
    return <span data-testid="policy-state">{policy.locked ? `locked:${policy.provider}` : 'unlocked'}</span>
  }

  it('retries on a subsequent mount after a transient pre-auth 401 failure', async () => {
    api.get
      .mockRejectedValueOnce(new Error('401 Unauthorized'))
      .mockResolvedValueOnce(LOCKED_BEDROCK_POLICY)

    const first = render(<PolicyProbe />)
    await waitFor(() => expect(api.get).toHaveBeenCalledTimes(1))
    expect(screen.getByTestId('policy-state')).toHaveTextContent('unlocked')
    first.unmount()

    render(<PolicyProbe />)
    await waitFor(() => expect(screen.getByTestId('policy-state')).toHaveTextContent('locked:bedrock'))
    expect(api.get).toHaveBeenCalledTimes(2)
  })
})

describe('LLMTierCard stale provider & embedding normalization under lock', () => {
  it('normalizes stale openrouter / aws_bedrock provider and embedding model on render and save', async () => {
    api.get.mockRejectedValue(new Error('404'))
    const onSaveChat = vi.fn()
    render(
      <LLMTierCard
        category="orchestrator_llm"
        title="Auto"
        description="Auto"
        icon={Bot}
        settings={[
          setting('orchestrator_llm', 'provider', 'aws_bedrock'),
          setting('orchestrator_llm', 'model', 'amazon.nova-lite-v1:0'),
          setting('orchestrator_llm', 'temperature', '0.7', 'float'),
        ]}
        onSave={onSaveChat}
        onReset={vi.fn()}
        saving={false}
        modelPolicy={LOCKED_BEDROCK_POLICY}
      />,
    )

    const providerSelect = screen.getByTestId('select-orchestrator_llm_provider') as HTMLSelectElement
    expect(providerSelect.value).toBe('bedrock')

    fireEvent.change(screen.getByLabelText(/temperature/i), { target: { value: '0.3' } })
    fireEvent.click(screen.getByRole('button', { name: /save/i }))
    expect(onSaveChat).toHaveBeenCalledWith({
      provider: 'bedrock',
      model: 'amazon.nova-lite-v1:0',
      temperature: '0.3',
    })

    cleanup()
    const onSaveEmb = vi.fn()
    render(
      <LLMTierCard
        category="embeddings"
        title="Embeddings"
        description="Vectors"
        icon={Database}
        settings={[
          setting('embeddings', 'provider', 'openrouter'),
          setting('embeddings', 'model', 'qwen/qwen3-embedding-8b'),
        ]}
        onSave={onSaveEmb}
        onReset={vi.fn()}
        saving={false}
        modelPolicy={LOCKED_BEDROCK_POLICY}
      />,
    )

    expect((screen.getByTestId('select-embeddings_provider') as HTMLSelectElement).value).toBe('bedrock')
    expect((screen.getByTestId('select-embeddings_model') as HTMLSelectElement).value).toBe('amazon.titan-embed-text-v2:0')
    fireEvent.click(screen.getByRole('button', { name: /save/i }))
    expect(onSaveEmb).toHaveBeenCalledWith({
      provider: 'bedrock',
      model: 'amazon.titan-embed-text-v2:0',
    })
  })
})

describe('OrchestratorLLMSection pinned-workspace recovery & alias handling', () => {
  it('recovers a workspace pinned to openrouter and atomically saves locked provider + allowed model', async () => {
    const staleConfig = {
      ...fallbackOrchestratorConfig(),
      llm: {
        provider: 'openrouter',
        model_id: 'anthropic/claude-opus-4.6',
        temperature: 0.7,
        max_tokens: 4000,
        top_p: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        stop: null,
        timeout: 180,
        fallback_model_id: null,
      },
    }
    api.get.mockImplementation(async (path: string) => {
      if (path === MODEL_POLICY_PATH) return LOCKED_BEDROCK_POLICY
      if (path === '/api/marketplace/llm/installed') return []
      throw new Error(`unmocked ${path}`)
    })
    api.request.mockImplementation(async (route: string, init?: { method?: string }) => {
      if (route === '/api/workspaces/current/orchestrator' && !init?.method) return staleConfig
      return { status: 'saved' }
    })

    function RecoveryHarness() {
      const cfg = useOrchestratorConfig()
      const modelOptions = useOrchestratorModelOptions(cfg.orchConfig?.llm?.provider || '')
      const llmSave = useLLMSave(cfg.orchConfig, cfg.setOrchConfig)
      return (
        <OrchestratorLLMSection
          orchConfig={cfg.orchConfig}
          modelOptions={modelOptions}
          formData={{}}
          saving={llmSave.selfSaving}
          onLLMChange={cfg.handleLLMChange}
          onLLMPatch={cfg.handleLLMPatch}
          onOrchChange={cfg.handleOrchChange}
          onInputChange={vi.fn()}
          onSave={llmSave.handleSaveLLM}
          onReset={llmSave.handleReset}
        />
      )
    }

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <RecoveryHarness />
      </QueryClientProvider>,
    )

    await waitFor(() => {
      expect(screen.getByTestId('orchestrator-model-disallowed')).toHaveTextContent(MODEL_DISALLOWED_NOTICE)
    })

    const selects = screen.getAllByTestId('select') as HTMLSelectElement[]
    const providerSelect = selects[0]
    const modelSelect = selects[1]
    expect(providerSelect.value).toBe('bedrock')
    expect(providerSelect.disabled).toBe(true)
    expect(Array.from(modelSelect.options).map((o) => o.value)).toEqual(LOCKED_BEDROCK_POLICY.allowed_models)

    fireEvent.change(modelSelect, { target: { value: 'amazon.nova-lite-v1:0' } })
    await waitFor(() => {
      expect(screen.queryByTestId('orchestrator-model-disallowed')).toBeNull()
    })

    fireEvent.click(screen.getByRole('button', { name: /save llm settings/i }))
    await waitFor(() => {
      const putCall = api.request.mock.calls.find(([, init]) => init?.method === 'PUT')
      expect(putCall).toBeDefined()
      const payload = JSON.parse(putCall![1].body)
      expect(payload.llm.provider).toBe('bedrock')
      expect(payload.llm.model_id).toBe('amazon.nova-lite-v1:0')
    })
  })
})

describe('ApiKeyProviderRow locked-mode UX', () => {
  it('shows workload-identity badge for locked provider, disables Test, and only permits disabling stale BYOK', () => {
    const onToggle = vi.fn()
    const onTest = vi.fn()
    const staleKey = {
      id: 42,
      provider: 'bedrock',
      display_name: null,
      masked_key: 'AKIA...1234',
      is_active: true,
      last_used_at: null,
      usage_count: 0,
      created_at: '2026-12-01T00:00:00Z',
      validation: null,
    }

    render(
      <ApiKeyProviderRow
        provider={{ value: 'bedrock', label: 'AWS Bedrock' }}
        keys={[staleKey]}
        byokOn={false}
        hasPlatformKey={false}
        testingKeyId={null}
        locked
        lockedProvider="bedrock"
        onToggleByok={onToggle}
        onTest={onTest}
        onDelete={vi.fn()}
      />,
    )

    expect(screen.getByText('Managed by install policy (workload identity)')).toBeInTheDocument()
    expect(screen.queryByText('No key available')).toBeNull()
    expect(screen.getByTitle('Test key')).toBeDisabled()
    expect(screen.getByRole('switch', { name: /use your aws bedrock key/i })).toBeDisabled()

    cleanup()
    render(
      <ApiKeyProviderRow
        provider={{ value: 'bedrock', label: 'AWS Bedrock' }}
        keys={[staleKey]}
        byokOn={true}
        hasPlatformKey={false}
        testingKeyId={null}
        locked
        lockedProvider="bedrock"
        onToggleByok={onToggle}
        onTest={onTest}
        onDelete={vi.fn()}
      />,
    )
    // Stale override can still be turned OFF while locked.
    expect(screen.getByRole('switch', { name: /use your aws bedrock key/i })).not.toBeDisabled()
  })
})

describe('PlatformApiKeysCard — locked vs unlocked', () => {
  it('filters to locked provider, renders notice, and disables Configure when locked', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === MODEL_POLICY_PATH) return LOCKED_BEDROCK_POLICY
      if (path === '/api/keys/platform-status') return { platform_keys: {} }
      throw new Error(`unmocked ${path}`)
    })

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <PlatformApiKeysCard />
      </QueryClientProvider>,
    )

    await waitFor(() => {
      expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    })
    expect(screen.getByText('AWS Bedrock')).toBeInTheDocument()
    expect(screen.queryByText('OpenAI')).toBeNull()
    expect(screen.getByRole('button', { name: /configure/i })).toBeDisabled()
  })

  it('shows all providers with enabled Configure buttons when unlocked', async () => {
    api.get.mockImplementation(async (path: string) => {
      if (path === MODEL_POLICY_PATH) return { locked: false, provider: null, allowed_models: [] }
      if (path === '/api/keys/platform-status') return { platform_keys: {} }
      throw new Error(`unmocked ${path}`)
    })

    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc}>
        <PlatformApiKeysCard />
      </QueryClientProvider>,
    )

    await waitFor(() => {
      expect(screen.getByText('OpenAI')).toBeInTheDocument()
    })
    expect(screen.queryByTestId('model-policy-locked-notice')).toBeNull()
    const configureButtons = screen.getAllByRole('button', { name: /configure/i })
    expect(configureButtons.length).toBeGreaterThan(1)
    expect(configureButtons[0]).not.toBeDisabled()
  })
})

describe('ReportNoteSection — enterprise vs local edition copy (US-301)', () => {
  const sampleReport = {
    id: 'pkg-1',
    digest: 'a'.repeat(64),
    status: 'pending',
    reportNote: null,
  } as any

  it('shows ENTERPRISE_REVIEW_NOTE in enterprise edition and LOCAL_REVIEW_NOTE in local edition', async () => {
    vi.resetModules()
    vi.doMock('@/lib/edition-name', () => ({ isEnterprise: true, resolveEdition: () => 'enterprise' }))
    const { ReportNoteSection: EnterpriseReportNoteSection } = await import('@/components/admin/themes/report-note-form')
    const qc1 = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc1}>
        <EnterpriseReportNoteSection report={sampleReport} hosted={false} />
      </QueryClientProvider>,
    )
    expect(screen.getByTestId('theme-local-review')).toHaveTextContent(ENTERPRISE_REVIEW_NOTE)
    expect(screen.getByTestId('theme-local-review')).not.toHaveTextContent('Local edition')
    cleanup()

    vi.resetModules()
    vi.doMock('@/lib/edition-name', () => ({ isEnterprise: false, resolveEdition: () => 'local' }))
    const { ReportNoteSection: LocalReportNoteSection } = await import('@/components/admin/themes/report-note-form')
    const qc2 = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={qc2}>
        <LocalReportNoteSection report={sampleReport} hosted={false} />
      </QueryClientProvider>,
    )
    expect(screen.getByTestId('theme-local-review')).toHaveTextContent(LOCAL_REVIEW_NOTE)
    vi.doUnmock('@/lib/edition-name')
  })
})
