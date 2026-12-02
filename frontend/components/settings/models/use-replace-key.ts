'use client'

/**
 * PRD-287 §4.5 — **Replace** saves the new key and deletes the old one only after the new one passes.
 *
 * `POST /api/keys` holds any number of keys for a provider (no uniqueness rule on `user_api_keys`), checks
 * the key before trusting it, and answers 201 either way: a key that fails is stored inactive, with the
 * outcome in `validation`. The resolver uses an active key, the most recently used first, so a passing new
 * key (stamped as used by its check) is the one calls go out on. So, step by step:
 *
 * 1. Save the new key (`POST /api/keys`). A refusal (400, 422) saves nothing: the old key is untouched.
 * 2. It failed its check: delete the new, inactive row (`DELETE /api/keys/{new id}`), so the old key stays
 *    the provider's only key and the list keeps showing it. The provider's words are shown.
 * 3. It passed: delete each old key of that provider (`DELETE /api/keys/{id}`).
 *
 * The workspace is never left without a key after a new key failed. A delete that fails is reported with
 * what is still saved, never dropped.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { apiClient } from '@/lib/api-client'
import type { AddKeyPayload, ApiKeyOut } from '../api-keys-types'
import { ADD_KEY_PATH } from '../use-add-api-key'
import { WHERE_CALLS_GO_KEY } from '../use-where-calls-go'
import { NEW_KEY_NOT_CHECKED, failedKeyNotRemoved, oldKeyNotRemoved } from './models-copy'

export interface ReplaceRequest {
  payload: AddKeyPayload
  /** The provider's keys saved now: deleted once the new key passes. */
  oldKeys: readonly ApiKeyOut[]
}

export type ReplaceResult =
  | { replaced: true; saved: ApiKeyOut }
  | { replaced: false; message: string }

export function keyPath(id: number): string {
  return `${ADD_KEY_PATH}/${id}`
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

async function deleteKeys(ids: readonly number[], wording: (message: string) => string): Promise<void> {
  for (const id of ids) {
    try {
      await apiClient.delete(keyPath(id))
    } catch (error) {
      throw new Error(wording(messageOf(error)))
    }
  }
}

export async function replaceKey({ payload, oldKeys }: ReplaceRequest): Promise<ReplaceResult> {
  const saved = await apiClient.post<ApiKeyOut>(ADD_KEY_PATH, payload)
  if (saved.validation?.valid !== true) {
    await deleteKeys([saved.id], failedKeyNotRemoved)
    return { replaced: false, message: saved.validation?.message || NEW_KEY_NOT_CHECKED }
  }
  await deleteKeys(oldKeys.filter((key) => key.id !== saved.id).map((key) => key.id), oldKeyNotRemoved)
  return { replaced: true, saved }
}

export function useReplaceKey() {
  const queryClient = useQueryClient()
  return useMutation<ReplaceResult, Error, ReplaceRequest>({
    mutationFn: replaceKey,
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ['api-keys'] })
      void queryClient.invalidateQueries({ queryKey: ['byok-preferences'] })
      void queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
      void queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    },
  })
}
