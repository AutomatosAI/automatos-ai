'use client'

/**
 * PRD-293 US-405, §4.7, D32 — the writes on a workspace's model keys, each made on its own, never with the
 * section's Save. Every one rejects when it was not made, so its row says why.
 *
 * - **Save a key.** With no key saved, the key is added (`POST /api/keys`): a key that fails its check is kept,
 *   marked inactive, and the row says the provider's words. With a key saved, it is replaced: the new key is
 *   checked first and the old one deleted only once the new one works (`replaceKey`). A key empty once trimmed
 *   is never sent, except an address saved alone for a provider whose key is optional (your own model server).
 * - **Remove** deletes every key of the provider (`DELETE /api/keys/{id}`), so the row reads Not set. A removal
 *   that deleted nothing changed nothing, so nothing is read again.
 * - **Test** (`POST /api/keys/{id}/test`).
 * - **Use my key** (`PUT /api/workspaces/current/byok-preferences`), only the switched provider.
 *
 * A key that passed may have moved Auto, or name agents that still cannot run (PRD-287 R16): `offer` shows it.
 * After each write that changed something, the keys, the switches, where model calls go and every read of an
 * agent's model are read again.
 */
import { useCallback, useMemo } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import type { AddKeyPayload, ApiKeyOut, ApiKeyTestResult } from '@/components/settings/api-keys-types'
import type { KeyFollowUpFields } from '@/components/settings/models/agents/agent-move-types'
import { refreshAgentReads } from '@/components/settings/models/agents/use-move-agents'
import { replaceKey } from '@/components/settings/models/use-replace-key'
import { ADD_KEY_PATH } from '@/components/settings/use-add-api-key'
import { WHERE_CALLS_GO_KEY } from '@/components/settings/use-where-calls-go'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'
import {
  ADDRESS_NEEDS_THE_KEY, EMPTY_KEY, KEY_TEST_FAILED, addressSavedButFailed, keySavedButFailed, newAddressRefused, newKeyRefused,
} from './copy'
import { BYOK_KEY, BYOK_PATH, KEYS_KEY } from './use-models-read'

/** What a key may carry beside itself: Azure's endpoint, your own server's address, a billed workspace. */
export interface KeyExtras {
  readonly base_url?: string
  readonly workspace_id?: string
}

export interface SaveKeyRequest {
  readonly provider: string
  readonly value: string
  readonly extras: KeyExtras
  /** The provider's keys saved now: replaced by the new one. */
  readonly saved: readonly ApiKeyOut[]
  /** The provider's key may be empty (your own model server's address saved alone). */
  readonly keyOptional?: boolean
}

export interface KeyWrites {
  saveKey(request: SaveKeyRequest): Promise<void>
  removeKeys(keys: readonly ApiKeyOut[]): Promise<void>
  /** Resolves with the provider's words when the key works. */
  testKey(id: number): Promise<string>
  switchOwnKey(provider: string, on: boolean): Promise<void>
}

/** A sentence of ours from `replaceKey` (it carries no HTTP status) is said as it is. */
function said(error: unknown): unknown {
  const status = (error as { status?: unknown } | null)?.status
  return error instanceof Error && typeof status !== 'number' ? new DraftRefusal(error.message) : error
}

/** Is a real key saved? The server masks an address saved with no key as an empty string (PRD-285 §5.3). */
function hasSavedKey(saved: readonly ApiKeyOut[]): boolean {
  return saved.some((key) => key.masked_key !== '')
}

/** What is sent. An empty key is sent only where the provider takes one and no real key would be replaced by it. */
function payloadOf({ provider, value, extras, keyOptional, saved }: SaveKeyRequest): AddKeyPayload {
  const typed = value.trim()
  if (!typed && !keyOptional) throw new DraftRefusal(EMPTY_KEY)
  if (!typed && hasSavedKey(saved)) throw new DraftRefusal(ADDRESS_NEEDS_THE_KEY)
  return { provider, api_key: typed, ...extras }
}

async function addOrReplace(request: SaveKeyRequest, offer: (answer: KeyFollowUpFields) => void): Promise<void> {
  const payload = payloadOf(request)
  const [savedButFailed, refused] = payload.api_key
    ? [keySavedButFailed, newKeyRefused] : [addressSavedButFailed, newAddressRefused]
  if (request.saved.length === 0) {
    const added = await apiClient.post<ApiKeyOut>(ADD_KEY_PATH, payload)
    if (added.validation && !added.validation.valid) throw new DraftRefusal(savedButFailed(added.validation.message))
    offer(added)
    return
  }
  const result = await replaceKey({ payload, oldKeys: request.saved }).catch((error: unknown) => { throw said(error) })
  if (!result.replaced) throw new DraftRefusal(refused(result.message))
  offer(result.saved)
}

export function useKeyWrites(offer: (answer: KeyFollowUpFields) => void): KeyWrites {
  const client = useQueryClient()
  const readAgain = useCallback(() => {
    void client.invalidateQueries({ queryKey: [...KEYS_KEY] })
    void client.invalidateQueries({ queryKey: [...BYOK_KEY] })
    void client.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
    void client.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    refreshAgentReads(client)
  }, [client])
  const runSaveKey = useStepUp((request: SaveKeyRequest) => addOrReplace(request, offer))
  const runDeleteKey = useStepUp((keyId: number) => apiClient.delete(`${ADD_KEY_PATH}/${keyId}`))

  return useMemo<KeyWrites>(() => ({
    saveKey: (request) => runSaveKey(request).finally(readAgain),
    removeKeys: async (keys) => {
      let removed = 0
      try {
        for (const key of keys) {
          await runDeleteKey(key.id)
          removed += 1
        }
      } finally {
        if (removed > 0) readAgain()
      }
    },
    testKey: async (id) => {
      const result = await apiClient.post<ApiKeyTestResult>(`${ADD_KEY_PATH}/${id}/test`).finally(readAgain)
      if (!result.valid) throw new DraftRefusal(result.message || KEY_TEST_FAILED)
      offer(result)
      return result.message
    },
    switchOwnKey: async (provider, on) => {
      await apiClient.put(BYOK_PATH, { byok_overrides: { [provider]: on } })
      readAgain()
    },
  }), [offer, readAgain, runDeleteKey, runSaveKey])
}
