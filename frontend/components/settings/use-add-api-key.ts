'use client'

/**
 * Saving a workspace key (`POST /api/keys`), for the forms that add one in place: the model popup's "Add a key"
 * (`api-key-form.tsx`, PRD-287 §4.4) and the key card (`components/models/key-card`). Settings → Models saves
 * its keys through `sections/models/use-key-writes.ts`, on this route too (`ADD_KEY_PATH`).
 *
 * The route validates the key before trusting it (issue #830): a bad key still comes back 201,
 * stored `is_active=false`, with the outcome in `validation`. A failed check toasts the provider's
 * own error and leaves the form open; `onSaved` runs only for a key that did not fail.
 *
 * A key that passed may have moved Auto and names the agents that still cannot run (PRD-287 R16): every read
 * of an agent's model is refreshed (`refreshAgentReads`), and the form shows the answer (`KeyFollowUp`).
 *
 * A caller that shows the result itself passes `{ quiet: true }`: no toast says it a second time. Every other
 * caller keeps the toasts.
 *
 * The key rides in the request body only (PRD-287 D12): once the save answers, the mutation that held it is
 * dropped from react-query's mutation cache (`forgetKeySave`), so no cache keeps the key after the request.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import type { QueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import { useStepUp } from '@/lib/theme-host/api'
import type { AddKeyPayload, ApiKeyOut } from './api-keys-types'
import { refreshAgentReads } from './models/agents/use-move-agents'
import { WHERE_CALLS_GO_KEY } from './use-where-calls-go'

export const ADD_KEY_PATH = '/api/keys'
export const ADD_KEY_MUTATION_KEY = ['add-api-key'] as const

/** Drops the save that carried `payload` from the mutation cache: the key it holds stays nowhere once answered. */
export function forgetKeySave(queryClient: QueryClient, payload: AddKeyPayload): void {
  const cache = queryClient.getMutationCache()
  cache
    .findAll({ mutationKey: [...ADD_KEY_MUTATION_KEY] })
    .filter((mutation) => mutation.state.variables === payload)
    .forEach((mutation) => cache.remove(mutation))
}

export interface AddApiKeyOptions {
  /** The caller shows the result in place: no toast. */
  quiet?: boolean
}

export function useAddApiKey(onSaved: (saved: ApiKeyOut) => void, { quiet = false }: AddApiKeyOptions = {}) {
  const queryClient = useQueryClient()
  const postKey = useStepUp((payload: AddKeyPayload) => apiClient.post<ApiKeyOut>(ADD_KEY_PATH, payload))
  return useMutation({
    mutationKey: [...ADD_KEY_MUTATION_KEY],
    mutationFn: (payload: AddKeyPayload) => postKey(payload),
    onSuccess: (saved: ApiKeyOut) => {
      queryClient.invalidateQueries({ queryKey: ['api-keys'] })
      queryClient.invalidateQueries({ queryKey: ['byok-preferences'] })
      queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
      refreshAgentReads(queryClient)  // PRD-287: the catalogue's counts, Auto's model, the agents that cannot run
      if (saved.validation && !saved.validation.valid) {
        // Stored inactive: never claim success for a key that failed. The form stays open so the
        // person can see the error and fix the key.
        if (!quiet) toast.error(`Key saved but failed validation: ${saved.validation.message}`)
        return
      }
      if (!quiet) toast.success('API key added successfully')
      onSaved(saved)
    },
    onError: (err: Error) => {
      if (!quiet) toast.error(`Failed to add key: ${err.message}`)
    },
    onSettled: (_saved: ApiKeyOut | undefined, _err: Error | null, payload: AddKeyPayload) => {
      forgetKeySave(queryClient, payload)
    },
  })
}
