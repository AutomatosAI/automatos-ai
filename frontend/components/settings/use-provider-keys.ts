'use client'

/**
 * The reads behind the providers' keys (PRD-54; Settings → Models since PRD-287): the providers a
 * workspace may hold a key for (the registry, filtered to the locked provider under an install lock,
 * PRD-284 US-302), the workspace's keys, the install's stored keys and the "use my key" switches.
 * Moved out of `ApiKeysSettingsTab` unchanged, so the component stays under the length rule.
 */
import { useMemo } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { useWorkspaceKeysAllowed } from '@/components/models/use-key-permission'
import { useModelPolicy } from '@/hooks/use-model-policy'
import { endpointLabel, providersForByok, useProviderRegistry } from '@/hooks/use-provider-registry'
import { apiClient } from '@/lib/api-client'
import { canonicalProvider } from '@/lib/api/model-policy'
import type { ApiKeyOut, ByokPreferences, PlatformKeyStatus } from './api-keys-types'

export function useProviderKeys() {
  const queryClient = useQueryClient()
  const policy = useModelPolicy()
  const registry = useProviderRegistry()
  const keysAllowed = useWorkspaceKeysAllowed()
  const providers = useMemo(() => {
    const all = providersForByok(registry).map((p) => ({ value: p.slug, label: p.label }))
    if (policy.locked && policy.provider) {
      return all.filter((p) => canonicalProvider(p.value) === policy.provider)
    }
    return all
  }, [registry, policy.locked, policy.provider])

  const keys = useQuery<ApiKeyOut[]>({
    queryKey: ['api-keys'],
    queryFn: () => apiClient.get<ApiKeyOut[]>('/api/keys'),
  })
  const { data: platformStatus } = useQuery<PlatformKeyStatus>({
    queryKey: ['platform-key-status'],
    queryFn: () => apiClient.get<PlatformKeyStatus>('/api/keys/platform-status'),
  })
  const { data: byokPrefs } = useQuery<ByokPreferences>({
    queryKey: ['byok-preferences'],
    queryFn: () => apiClient.get<ByokPreferences>('/api/workspaces/current/byok-preferences'),
  })

  return {
    policy,
    providers,
    keys: keys.data ?? [],
    isLoading: keys.isLoading,
    isError: keys.isError,
    retry: () => queryClient.invalidateQueries({ queryKey: ['api-keys'] }),
    byokOverrides: byokPrefs?.byok_overrides ?? {},
    platformKeys: platformStatus?.platform_keys ?? {},
    /** The install keeps keys to itself (PRD-287 D14); false while the registry loads. */
    keysKept: keysAllowed === false,
    addressLabel: (slug: string) => endpointLabel(registry, slug),
  }
}

/** This provider's keys, under any of its names. */
export function keysOf(keys: readonly ApiKeyOut[], provider: string): ApiKeyOut[] {
  return keys.filter((k) => canonicalProvider(k.provider) === canonicalProvider(provider))
}
