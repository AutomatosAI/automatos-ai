'use client'

/**
 * PRD-293 US-405, US-111, D32 — the operator's writes on the install's provider keys, each on its own: saved with
 * `PUT /api/keys/platform` (`{provider, api_key}`) and removed with `DELETE /api/keys/platform/{provider}`, both a
 * system admin's. A key empty once trimmed is never sent. The server reads the key on its next call, so Cohere's
 * key is used by the next search without a restart.
 *
 * After each write, whether the install holds each key, where model calls go and the catalogue are read again.
 */
import { useCallback, useMemo } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { WHERE_CALLS_GO_KEY } from '@/components/settings/use-where-calls-go'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'
import { EMPTY_KEY } from './copy'
import { PLATFORM_STATUS_KEY } from './use-models-read'

const PLATFORM_KEY_PATH = '/api/keys/platform'
export const COHERE_PROVIDER = 'cohere'

export interface InstallKeyWrites {
  save(provider: string, value: string): Promise<void>
  remove(provider: string): Promise<void>
}

export function useInstallKeyWrites(): InstallKeyWrites {
  const client = useQueryClient()
  const readAgain = useCallback(() => {
    void client.invalidateQueries({ queryKey: [...PLATFORM_STATUS_KEY] })
    void client.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
    void client.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
  }, [client])
  const putPlatformKey = useStepUp((provider: string, apiKey: string) =>
    apiClient.put(PLATFORM_KEY_PATH, { provider, api_key: apiKey }),
  )
  const deletePlatformKey = useStepUp((provider: string) =>
    apiClient.delete(`${PLATFORM_KEY_PATH}/${encodeURIComponent(provider)}`),
  )
  return useMemo<InstallKeyWrites>(() => ({
    save: async (provider, value) => {
      const typed = value.trim()
      if (!typed) throw new DraftRefusal(EMPTY_KEY)
      await putPlatformKey(provider, typed).finally(readAgain)
    },
    remove: async (provider) => {
      await deletePlatformKey(provider).finally(readAgain)
    },
  }), [deletePlatformKey, putPlatformKey, readAgain])
}
