/**
 * PRD-239 S5 — the agent model picker is keyed by ROUTE: "Kimi K3 via NVIDIA"
 * and "Kimi K3 via OpenRouter" are two picks, the stored pair resolves to the
 * exact route, and a saved model that is gone says so.
 */
import { describe, it, expect, vi, afterEach } from 'vitest'
import { render, screen, cleanup } from '@testing-library/react'
import React from 'react'

const hook = vi.hoisted(() => ({ useWorkspaceModels: vi.fn(), useModelPolicy: vi.fn() }))
vi.mock('@/hooks/use-model-api', () => ({ useWorkspaceModels: hook.useWorkspaceModels }))
vi.mock('@/hooks/use-model-policy', () => ({ useModelPolicy: hook.useModelPolicy }))
vi.mock('framer-motion', () => ({ motion: { div: (p: any) => <div>{p.children}</div> } }))

import { ModelSelector, resolveRoute, routeKey, servingProviderOf } from '../model-selector'
import type { ModelInfo } from '@/hooks/use-model-api'
import { MODEL_POLICY_LOCKED_NOTICE, UNLOCKED_MODEL_POLICY } from '@/lib/api/model-policy'

function row(over: Partial<ModelInfo>): ModelInfo {
  return {
    id: 1,
    provider: 'moonshotai',
    serving_provider: 'openrouter',
    serving_provider_label: 'OpenRouter',
    model_id: 'moonshotai/kimi-k3',
    display_name: 'Kimi K3',
    model_family: 'moonshotai',
    context_window: 262144,
    max_output_tokens: 32768,
    input_cost_per_1k: 0.003,
    output_cost_per_1k: 0.015,
    capabilities: {},
    recommended_for: [],
    supports_functions: true,
    supports_vision: false,
    supports_streaming: true,
    status: 'active',
    tier: 'openrouter',
    ...over,
  }
}

const kimiOpenRouter = row({ id: 1555 })
const kimiNvidia = row({ id: 1114, serving_provider: 'nvidia', serving_provider_label: 'NVIDIA', tier: 'byok', input_cost_per_1k: 0 })
const opus = row({ id: 1306, provider: 'anthropic', model_id: 'anthropic/claude-opus-4.6', display_name: 'Claude Opus 4.6' })
const models = [kimiOpenRouter, kimiNvidia, opus]

afterEach(() => {
  cleanup()
  hook.useWorkspaceModels.mockReset()
  hook.useModelPolicy.mockReset()
})

describe('route helpers', () => {
  it('keys an option by route and model id, like the backend installed-ids', () => {
    expect(routeKey('nvidia', 'moonshotai/kimi-k3')).toBe('nvidia:moonshotai/kimi-k3')
    expect(servingProviderOf({ serving_provider: undefined, provider: 'openai' })).toBe('openai')
  })

  it('resolves the stored pair to the exact route, else the first route offering the id', () => {
    expect(resolveRoute(models, 'moonshotai/kimi-k3', 'nvidia')).toBe(kimiNvidia)
    expect(resolveRoute(models, 'moonshotai/kimi-k3', 'openrouter')).toBe(kimiOpenRouter)
    expect(resolveRoute(models, 'moonshotai/kimi-k3', undefined)).toBe(kimiOpenRouter)
    expect(resolveRoute(models, 'deepseek/deepseek-coder', 'openrouter')).toBeNull()
    expect(resolveRoute(undefined, 'x', 'y')).toBeNull()
  })
})

describe('ModelSelector', () => {
  it('shows the stored route and its serving provider', () => {
    hook.useModelPolicy.mockReturnValue(UNLOCKED_MODEL_POLICY)
    hook.useWorkspaceModels.mockReturnValue({ data: models, isLoading: false, error: null })
    render(<ModelSelector value="moonshotai/kimi-k3" provider="nvidia" onChange={vi.fn()} />)
    expect(screen.queryByTestId('model-unavailable')).toBeNull()
    expect(screen.getByText(/served by/)).toHaveTextContent('served by NVIDIA')
  })

  it('says so when the saved model is not installed any more', () => {
    hook.useModelPolicy.mockReturnValue(UNLOCKED_MODEL_POLICY)
    hook.useWorkspaceModels.mockReturnValue({ data: models, isLoading: false, error: null })
    render(<ModelSelector value="deepseek/deepseek-coder" provider="openrouter" onChange={vi.fn()} />)
    expect(screen.getByTestId('model-unavailable')).toHaveTextContent('deepseek/deepseek-coder')
    expect(screen.getByTestId('model-unavailable')).toHaveTextContent('via openrouter')
  })

  it('shows the install-policy notice and flags a disallowed saved model when locked', () => {
    const bedrockNova = row({
      id: 2001,
      provider: 'amazon',
      serving_provider: 'bedrock',
      serving_provider_label: 'AWS Bedrock',
      model_id: 'amazon.nova-lite-v1:0',
      display_name: 'Amazon Nova Lite',
      tier: 'direct',
    })
    hook.useModelPolicy.mockReturnValue({
      locked: true,
      provider: 'bedrock',
      allowed_models: ['amazon.nova-lite-v1:0'],
      default_model: 'amazon.nova-lite-v1:0',
      system_model: 'amazon.nova-lite-v1:0',
      embedding_model: 'amazon.titan-embed-text-v2:0',
    })
    hook.useWorkspaceModels.mockReturnValue({ data: [...models, bedrockNova], isLoading: false, error: null })
    render(<ModelSelector value="anthropic/claude-opus-4.6" provider="openrouter" onChange={vi.fn()} />)

    expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    expect(screen.getByTestId('model-unavailable')).toHaveTextContent('Model disallowed by install policy')
  })

  it('synthesizes allowed models when workspace catalog is empty under lock and accepts aws_bedrock alias', () => {
    hook.useModelPolicy.mockReturnValue({
      locked: true,
      provider: 'bedrock',
      allowed_models: ['amazon.nova-lite-v1:0', 'eu.anthropic.claude-haiku-4-5-20251001-v1:0'],
      default_model: 'amazon.nova-lite-v1:0',
      system_model: 'amazon.nova-lite-v1:0',
      embedding_model: 'amazon.titan-embed-text-v2:0',
    })
    hook.useWorkspaceModels.mockReturnValue({ data: [], isLoading: false, error: null })
    render(<ModelSelector value="amazon.nova-lite-v1:0" provider="aws_bedrock" onChange={vi.fn()} />)

    expect(screen.getByTestId('model-policy-locked-notice')).toHaveTextContent(MODEL_POLICY_LOCKED_NOTICE)
    expect(screen.queryByTestId('model-unavailable')).toBeNull()
    expect(screen.getByText(/served by/)).toHaveTextContent('served by bedrock')
  })
})

describe('ModelSelector under a lock on your own model server (PRD-285 US-303)', () => {
  const OWN_SERVER_LOCK = {
    locked: true,
    provider: 'own_server',
    allowed_models: ['llama-3.3-70b-instruct'],
    default_model: 'llama-3.3-70b-instruct',
    system_model: 'llama-3.3-70b-instruct',
    embedding_model: 'nomic-embed-text',
    provider_label: 'Your own model server',
    host: 'http://10.0.0.5:8000',
  }

  it('names the server and its host, and serves an allowed model from it', () => {
    hook.useModelPolicy.mockReturnValue(OWN_SERVER_LOCK)
    hook.useWorkspaceModels.mockReturnValue({ data: [], isLoading: false, error: null })
    render(<ModelSelector value="llama-3.3-70b-instruct" provider="own_server" onChange={vi.fn()} />)

    expect(screen.getByTestId('model-policy-locked-notice').textContent).toBe(
      `${MODEL_POLICY_LOCKED_NOTICE}: Your own model server at http://10.0.0.5:8000`,
    )
    expect(screen.queryByTestId('model-unavailable')).toBeNull()
    expect(screen.getByText(/served by/)).toHaveTextContent('served by Your own model server')
  })

  it('flags a saved model the lock does not allow', () => {
    hook.useModelPolicy.mockReturnValue(OWN_SERVER_LOCK)
    hook.useWorkspaceModels.mockReturnValue({ data: models, isLoading: false, error: null })
    render(<ModelSelector value="anthropic/claude-opus-4.6" provider="openrouter" onChange={vi.fn()} />)

    expect(screen.getByTestId('model-unavailable')).toHaveTextContent('Model disallowed by install policy')
  })
})

describe('ModelSelector: a model that cannot use tools (PRD-285 §5.7)', () => {
  const ownServerNoTools = row({
    id: 3001,
    provider: 'own_server',
    serving_provider: 'own_server',
    serving_provider_label: 'Your own model server',
    model_id: 'gemma-4-26b-it',
    display_name: 'gemma-4-26b-it',
    input_cost_per_1k: 0,
    output_cost_per_1k: 0,
    supports_functions: false,
    tier: 'direct',
  })
  const withOwnServer = [...models, ownServerNoTools]

  it('says so in one plain line when the chosen model cannot use tools', () => {
    hook.useModelPolicy.mockReturnValue(UNLOCKED_MODEL_POLICY)
    hook.useWorkspaceModels.mockReturnValue({ data: withOwnServer, isLoading: false, error: null })
    render(<ModelSelector value="gemma-4-26b-it" provider="own_server" onChange={vi.fn()} />)
    expect(screen.getByTestId('model-no-tools')).toHaveTextContent('This model cannot use tools.')
  })

  it('shows no such line for a model that can use tools', () => {
    hook.useModelPolicy.mockReturnValue(UNLOCKED_MODEL_POLICY)
    hook.useWorkspaceModels.mockReturnValue({ data: withOwnServer, isLoading: false, error: null })
    render(<ModelSelector value="moonshotai/kimi-k3" provider="nvidia" onChange={vi.fn()} />)
    expect(screen.queryByTestId('model-no-tools')).toBeNull()
    expect(screen.queryByText('This model cannot use tools.')).toBeNull()
  })
})
