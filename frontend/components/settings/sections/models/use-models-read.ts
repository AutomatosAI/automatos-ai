'use client'

/**
 * PRD-293 US-405 — the first read of Settings → Models: the workspace's keys (`GET /api/keys`, with when and by
 * whom each was saved, US-210), its "use my key" switches (`GET /api/workspaces/current/byok-preferences`) and the
 * model policy with why each control is locked (`GET /api/models/policy`, US-216). The section draws its form
 * only once all three have answered; a read that never answered is a failed load, with Retry.
 *
 * The policy is read here under a key of its own: the app's shared read answers "unlocked" when the read fails,
 * which is right for a model popup and wrong for a form whose locked rows depend on it.
 *
 * The install's stored keys (`GET /api/keys/platform-status`) say only whether the install's key is in use, so
 * they are read beside the first read, not in it.
 */
import { useQuery } from '@tanstack/react-query'

import type { ApiKeyOut, ByokPreferences, PlatformKeyStatus } from '@/components/settings/api-keys-types'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { apiClient } from '@/lib/api-client'
import { fetchModelPolicyResult } from '@/lib/api/model-policy'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { FAILED_DETAIL } from './copy'

const KEYS_PATH = '/api/keys'
export const KEYS_KEY = ['api-keys'] as const
export const BYOK_PATH = '/api/workspaces/current/byok-preferences'
export const BYOK_KEY = ['byok-preferences'] as const
const PLATFORM_STATUS_PATH = '/api/keys/platform-status'
export const PLATFORM_STATUS_KEY = ['platform-key-status'] as const
const MODELS_POLICY_KEY = ['settings', 'models', 'policy'] as const

const POLICY_UNREAD = 'The model policy could not be read.'

/** The policy, or a failure: never "unlocked" in place of an answer. */
async function readPolicy(): Promise<ModelPolicy> {
  const { policy, ok } = await fetchModelPolicyResult()
  if (!ok) throw new Error(POLICY_UNREAD)
  return policy
}

export interface ModelsRead {
  readonly read: SectionRead
  /** Undefined until the first read has answered. */
  readonly keys: readonly ApiKeyOut[] | undefined
  readonly policy: ModelPolicy | undefined
  readonly ownKeyOn: Readonly<Record<string, boolean>>
  /** Provider slug → the install holds a key for it; empty until read. */
  readonly installKeys: PlatformKeyStatus['platform_keys']
  /** The install's keys could not be read: only the cards that show them say so. */
  readonly installKeysFailed: boolean
  readonly retryInstallKeys: () => void
}

const NONE: Readonly<Record<string, never>> = {}

export function useModelsRead(): ModelsRead {
  const keys = useQuery<ApiKeyOut[]>({
    queryKey: [...KEYS_KEY], queryFn: () => apiClient.get<ApiKeyOut[]>(KEYS_PATH), refetchOnWindowFocus: false,
  })
  const prefs = useQuery<ByokPreferences>({
    queryKey: [...BYOK_KEY], queryFn: () => apiClient.get<ByokPreferences>(BYOK_PATH), refetchOnWindowFocus: false,
  })
  const policy = useQuery<ModelPolicy>({ queryKey: [...MODELS_POLICY_KEY], queryFn: readPolicy, refetchOnWindowFocus: false })
  const install = useQuery<PlatformKeyStatus>({
    queryKey: [...PLATFORM_STATUS_KEY],
    queryFn: () => apiClient.get<PlatformKeyStatus>(PLATFORM_STATUS_PATH),
    refetchOnWindowFocus: false,
  })
  return {
    read: sectionReadOf([keys, prefs, policy], FAILED_DETAIL),
    keys: keys.data,
    policy: policy.data,
    ownKeyOn: prefs.data?.byok_overrides ?? NONE,
    installKeys: install.data?.platform_keys ?? NONE,
    installKeysFailed: install.isError,
    retryInstallKeys: () => { void install.refetch() },
  }
}
