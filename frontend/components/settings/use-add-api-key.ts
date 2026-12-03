'use client'

/**
 * Saving a workspace key (`POST /api/keys`), for every form that adds one: Settings' Add API Key
 * dialog and the model popup's "Add a key" (PRD-287 §4.4).
 *
 * The route validates the key before trusting it (issue #830): a bad key still comes back 201,
 * stored `is_active=false`, with the outcome in `validation`. A failed check toasts the provider's
 * own error and leaves the form open; `onSaved` runs only for a key that did not fail.
 *
 * A key that passed may have moved Auto and names the agents that still cannot run (PRD-287 R16): every read
 * of an agent's model is refreshed (`refreshAgentReads`), and the form shows the answer (`KeyFollowUp`).
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { apiClient } from '@/lib/api-client'
import type { AddKeyPayload, ApiKeyOut } from './api-keys-types'
import { refreshAgentReads } from './models/agents/use-move-agents'
import { WHERE_CALLS_GO_KEY } from './use-where-calls-go'

export const ADD_KEY_PATH = '/api/keys'

export function useAddApiKey(onSaved: (saved: ApiKeyOut) => void) {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: (payload: AddKeyPayload) => apiClient.post<ApiKeyOut>(ADD_KEY_PATH, payload),
    onSuccess: (saved: ApiKeyOut) => {
      queryClient.invalidateQueries({ queryKey: ['api-keys'] })
      queryClient.invalidateQueries({ queryKey: ['byok-preferences'] })
      queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
      refreshAgentReads(queryClient)  // PRD-287: the catalogue's counts, Auto's model, the agents that cannot run
      if (saved.validation && !saved.validation.valid) {
        // Stored inactive: never claim success for a key that failed. The form stays open so the
        // person can see the error and fix the key.
        toast.error(`Key saved but failed validation: ${saved.validation.message}`)
        return
      }
      toast.success('API key added successfully')
      onSaved(saved)
    },
    onError: (err: Error) => {
      toast.error(`Failed to add key: ${err.message}`)
    },
  })
}
