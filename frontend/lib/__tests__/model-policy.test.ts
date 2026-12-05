/**
 * PRD-284 US-302, PRD-285 US-303 — the model policy client (`lib/api/model-policy.ts`): it reads
 * `GET /api/models/policy`, answers "unlocked" when the read fails, keeps the own-server lock's `provider_label`
 * and `host` and a Bedrock lock's PRD-284 shape, names the locked server, and folds a provider's legacy names
 * into one.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import {
  MODEL_POLICY_PATH,
  UNLOCKED_MODEL_POLICY,
  canonicalProvider,
  getModelPolicy,
  lockedProviderName,
  type ModelPolicy,
} from '@/lib/api/model-policy'

const HOST = 'http://10.0.0.5:8000'

const LOCKED_BEDROCK_POLICY: ModelPolicy = {
  locked: true,
  provider: 'bedrock',
  allowed_models: ['amazon.nova-lite-v1:0', 'eu.anthropic.claude-haiku-4-5-20251001-v1:0'],
  default_model: 'amazon.nova-lite-v1:0',
  system_model: 'amazon.nova-lite-v1:0',
  embedding_model: 'amazon.titan-embed-text-v2:0',
}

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

beforeEach(() => {
  api.get.mockReset()
})

describe('getModelPolicy()', () => {
  it('reads GET /api/models/policy and normalizes a locked policy', async () => {
    api.get.mockResolvedValueOnce(LOCKED_BEDROCK_POLICY)
    const result = await getModelPolicy()
    expect(api.get).toHaveBeenCalledWith(MODEL_POLICY_PATH)
    expect(result).toEqual(LOCKED_BEDROCK_POLICY)
  })

  it('degrades gracefully to unlocked policy when the endpoint returns 404 or fails', async () => {
    api.get.mockRejectedValueOnce(new Error('404 Not Found'))
    expect(await getModelPolicy()).toEqual(UNLOCKED_MODEL_POLICY)
  })
})

describe('the policy client under a lock on your own model server', () => {
  it('keeps provider_label and host, and names the server with its host', async () => {
    api.get.mockResolvedValueOnce(LOCKED_OWN_SERVER_POLICY)
    const policy = await getModelPolicy()
    expect(policy).toStrictEqual(LOCKED_OWN_SERVER_POLICY)
    expect(lockedProviderName(policy)).toBe(`Your own model server at ${HOST}`)
    expect(lockedProviderName({ ...LOCKED_OWN_SERVER_POLICY, host: null })).toBe('Your own model server')
  })

  it('keeps a Bedrock answer in PRD-284 shape, with no name for the notice', async () => {
    api.get.mockResolvedValueOnce(LOCKED_BEDROCK_POLICY)
    const policy = await getModelPolicy()
    expect(policy).toStrictEqual(LOCKED_BEDROCK_POLICY)
    expect(lockedProviderName(policy)).toBeNull()
  })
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
