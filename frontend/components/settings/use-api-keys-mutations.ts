'use client'

/**
 * Mutations shared by the "Your API Keys" list (PRD-54, issue #830):
 * delete, test (`POST /api/keys/{id}/test`), and the per-provider BYOK
 * toggle. Split out of `ApiKeysSettingsTab` to keep that component under
 * the 150-line React component limit.
 */
import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { toast } from 'sonner'
import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { apiClient } from '@/lib/api-client'
import type { ApiKeyTestResult } from './api-keys-types'
import { hasFollowUp } from './models/agents/key-follow-up-view'
import { refreshAgentReads } from './models/agents/use-move-agents'
import { WHERE_CALLS_GO_KEY } from './use-where-calls-go'

export function useApiKeysMutations() {
  const queryClient = useQueryClient()
  const [testingKeyId, setTestingKeyId] = useState<number | null>(null)

  const deleteKeyMutation = useMutation({
    mutationFn: (id: number) => apiClient.delete(`/api/keys/${id}`),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['api-keys'] })
      queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
      queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })  // PRD-287: who pays and the counts move
      toast.success('API key deleted')
    },
    onError: (err: Error) => {
      toast.error(`Failed to delete key: ${err.message}`)
    },
  })

  const testKeyMutation = useMutation({
    mutationFn: (id: number) => {
      setTestingKeyId(id)
      return apiClient.post<ApiKeyTestResult>(`/api/keys/${id}/test`)
    },
    onSuccess: (result) => {
      queryClient.invalidateQueries({ queryKey: [...WHERE_CALLS_GO_KEY] })
      refreshAgentReads(queryClient)  // PRD-287 R16: a passing Test may have moved Auto
      if (result.valid) {
        // A passing Test with something to show opens the follow-up dialog, which says the result itself.
        if (!hasFollowUp(result)) toast.success('Key is valid')
      } else {
        toast.error(result.message || 'Key test failed')
      }
      setTestingKeyId(null)
    },
    onError: (err: Error) => {
      toast.error(`Test failed: ${err.message}`)
      setTestingKeyId(null)
    },
  })

  const saveByokMutation = useMutation({
    mutationFn: (overrides: Record<string, boolean>) =>
      apiClient.put('/api/workspaces/current/byok-preferences', { byok_overrides: overrides }),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['byok-preferences'] })
      queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    },
    onError: (err: Error) => {
      toast.error(`Failed to save preference: ${err.message}`)
    },
  })

  return { deleteKeyMutation, testKeyMutation, saveByokMutation, testingKeyId }
}
