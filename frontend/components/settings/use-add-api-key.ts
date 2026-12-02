'use client'

/**
 * Saving a workspace key (`POST /api/keys`), for every form that adds one: Settings' Add API Key
 * dialog and the model popup's "Add a key" (PRD-287 §4.4).
 *
 * The route validates the key before trusting it (issue #830): a bad key still comes back 201,
 * stored `is_active=false`, with the outcome in `validation`. A failed check toasts the provider's
 * own error and leaves the form open; `onSaved` runs only for a key that did not fail.
 */
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { apiClient } from '@/lib/api-client'
import type { AddKeyPayload, ApiKeyOut } from './api-keys-types'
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
      queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })  // PRD-287: the Models tab's counts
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
