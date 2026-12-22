/**
 * PRD-236 S0.6 — the provider registry hook degrades honestly.
 *
 * The settings pages and the onboarding card render the backend registry; when
 * that call is unavailable (stubbed client, network failure, malformed body)
 * they must render exactly the list they rendered before PRD-236.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

// vi.mock is hoisted above every other statement, so the mock fn must be
// hoisted with it (a plain `const` here is a temporal-dead-zone error in CI).
const { getMock } = vi.hoisted(() => ({ getMock: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: { get: getMock } }))

import {
  type ProviderRegistry,
  STATIC_PROVIDER_FALLBACK,
  chatProviders,
  endpointInputType,
  endpointIsOptional,
  endpointLabel,
  endpointNote,
  endpointPlaceholder,
  hostsVendorModels,
  keyIsOptional,
  keyPlaceholder,
  loadProviderRegistry,
  providerNotes,
  providersForByok,
  providersForPlatformKeys,
  resetProviderRegistryCache,
} from '@/hooks/use-provider-registry'

const registryFromBackend = {
  edition: 'saas' as const,
  providers: [
    ...STATIC_PROVIDER_FALLBACK.providers.slice(0, 4),
    {
      slug: 'nvidia',
      label: 'NVIDIA',
      kind: 'hosted_open' as const,
      chat: true,
      embeddings: false,
      byok: true,
      platform_key: false,
      hosts_vendor_models: true,
      free: true,
      key_placeholder: 'nvapi-…',
      docs_url: 'https://build.nvidia.com/',
      terms_note: 'NVIDIA trial: testing and evaluation only.',
      rate_limit_note: 'About 40 requests per minute.',
    },
  ],
}

afterEach(() => {
  resetProviderRegistryCache()
  getMock.mockReset()
})

describe('loadProviderRegistry', () => {
  it('returns the backend registry when the call succeeds, fetching once', async () => {
    getMock.mockResolvedValue(registryFromBackend)
    const first = await loadProviderRegistry()
    const second = await loadProviderRegistry()
    expect(first).toBe(second)
    expect(getMock).toHaveBeenCalledTimes(1)
    expect(getMock).toHaveBeenCalledWith('/api/keys/providers')
    expect(first.providers.map((p) => p.slug)).toContain('nvidia')
  })

  it('falls back to the static list when the call fails', async () => {
    getMock.mockRejectedValue(new Error('offline'))
    const registry = await loadProviderRegistry()
    expect(registry).toBe(STATIC_PROVIDER_FALLBACK)
    expect(registry.providers.map((p) => p.slug)).toEqual([
      'openai', 'anthropic', 'google', 'openrouter', 'deepseek',
      'azure', 'bedrock', 'grok', 'cohere', 'huggingface',
    ])
  })

  it('falls back when the body is not a registry', async () => {
    getMock.mockResolvedValue({ nope: true })
    expect(await loadProviderRegistry()).toBe(STATIC_PROVIDER_FALLBACK)
  })
})

describe('helpers', () => {
  it('platform-key list drops byok_only providers, BYOK list keeps them', () => {
    expect(providersForPlatformKeys(registryFromBackend).map((p) => p.slug)).not.toContain('nvidia')
    expect(providersForByok(registryFromBackend).map((p) => p.slug)).toContain('nvidia')
  })

  it('knows which providers host vendor-prefixed models', () => {
    expect(hostsVendorModels(registryFromBackend, 'openrouter')).toBe(true)
    expect(hostsVendorModels(registryFromBackend, 'nvidia')).toBe(true)
    expect(hostsVendorModels(registryFromBackend, 'openai')).toBe(false)
    expect(hostsVendorModels(STATIC_PROVIDER_FALLBACK, 'openrouter')).toBe(true)
  })

  it('surfaces the trial and rate-limit notes and the key placeholder', () => {
    expect(providerNotes(registryFromBackend, 'nvidia')).toHaveLength(2)
    expect(providerNotes(registryFromBackend, 'openai')).toEqual([])
    expect(keyPlaceholder(registryFromBackend, 'nvidia')).toBe('nvapi-…')
    expect(keyPlaceholder(registryFromBackend, 'unknown')).toBe('Paste your API key')
  })

  it('surfaces a setup note: Azure says the model field is the deployment name (#873)', () => {
    const setup = 'The model field is your deployment name in Microsoft Foundry.'
    const registry = {
      edition: 'saas' as const,
      providers: [{ ...STATIC_PROVIDER_FALLBACK.providers[5], setup_note: setup }],
    }
    expect(registry.providers[0].slug).toBe('azure')
    expect(providerNotes(registry, 'azure')).toEqual([setup])
  })

  it('chat providers exclude key-only ones', () => {
    expect(chatProviders(STATIC_PROVIDER_FALLBACK).map((p) => p.slug)).not.toContain('cohere')
  })
})

describe('your own model server (PRD-285)', () => {
  const ownServerRegistry: ProviderRegistry = {
    edition: 'enterprise',
    providers: [
      STATIC_PROVIDER_FALLBACK.providers[0],
      STATIC_PROVIDER_FALLBACK.providers[5],
      {
        ...STATIC_PROVIDER_FALLBACK.providers[0],
        slug: 'own_server',
        label: 'Your own model server',
        kind: 'own',
        free: true,
        platform_key: false,
        endpoint_placeholder: 'http://model-server:8000/v1',
        setup_note: 'Include /v1 in the address if your server needs it.',
        key_optional: true,
      },
    ],
  }

  it('lets its key be empty, and no other provider\'s', () => {
    expect(keyIsOptional(ownServerRegistry, 'own_server')).toBe(true)
    expect(keyIsOptional(ownServerRegistry, 'openai')).toBe(false)
    expect(keyIsOptional(ownServerRegistry, 'azure')).toBe(false)
    expect(keyIsOptional(STATIC_PROVIDER_FALLBACK, 'own_server')).toBe(false)
  })

  it('calls its address field "Address", and Azure\'s still "Endpoint"', () => {
    expect(endpointLabel(ownServerRegistry, 'own_server')).toBe('Address')
    expect(endpointLabel(ownServerRegistry, 'azure')).toBe('Endpoint')
  })

  it('has no address note where the edition does not guard it', () => {
    expect(endpointNote(ownServerRegistry, 'own_server')).toBeNull()
    expect(endpointNote(STATIC_PROVIDER_FALLBACK, 'azure')).toBeNull()
  })
})

describe('your own model server on a shared install (PRD-285 Wave 4)', () => {
  const note = 'This install calls only a public https:// address.'
  const guardedRegistry: ProviderRegistry = {
    edition: 'saas',
    providers: [
      STATIC_PROVIDER_FALLBACK.providers[0],
      { ...STATIC_PROVIDER_FALLBACK.providers[5], endpoint_note: note },
      {
        ...STATIC_PROVIDER_FALLBACK.providers[0],
        slug: 'own_server',
        label: 'Your own model server',
        kind: 'own',
        byok: true,
        platform_key: false,
        endpoint_placeholder: 'https://models.example.com/v1',
        endpoint_note: note,
        key_optional: true,
      },
    ],
  }

  it('offers it for a workspace key, as the registry says', () => {
    expect(providersForByok(guardedRegistry).map((p) => p.slug)).toContain('own_server')
  })

  it('carries the public https:// example and the note for its address, and Azure\'s note too', () => {
    expect(endpointPlaceholder(guardedRegistry, 'own_server')).toBe('https://models.example.com/v1')
    expect(endpointNote(guardedRegistry, 'own_server')).toBe(note)
    expect(endpointNote(guardedRegistry, 'azure')).toBe(note)
    expect(endpointNote(guardedRegistry, 'openai')).toBeNull()
  })
})

describe('AWS Bedrock region (#1173)', () => {
  it('labels Bedrock as Region, uses text input, marks it optional, and carries no URL note', () => {
    expect(endpointLabel(STATIC_PROVIDER_FALLBACK, 'bedrock')).toBe('Region')
    expect(endpointPlaceholder(STATIC_PROVIDER_FALLBACK, 'bedrock')).toBe('eu-west-1')
    expect(endpointInputType(STATIC_PROVIDER_FALLBACK, 'bedrock')).toBe('text')
    expect(endpointIsOptional(STATIC_PROVIDER_FALLBACK, 'bedrock')).toBe(true)
    expect(endpointNote(STATIC_PROVIDER_FALLBACK, 'bedrock')).toBeNull()

    expect(endpointInputType(STATIC_PROVIDER_FALLBACK, 'azure')).toBe('url')
    expect(endpointIsOptional(STATIC_PROVIDER_FALLBACK, 'azure')).toBe(false)
  })
})
