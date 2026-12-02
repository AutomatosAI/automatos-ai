'use client'

/**
 * PRD-287 US-204 and US-307 — the deployments of one scope (a workspace's or the install's): the list, and
 * name, change and remove. Each refusal reaches the caller with the server's `detail` as its message. A
 * change refreshes the list, the model popup's reads (MODEL_CATALOG_KEY) and the installed-model list the
 * remaining pickers read.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { MODEL_CATALOG_KEY } from '@/components/models/catalog-query'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import { DEPLOYMENT_PATHS } from './deployment-types'
import type { AzureDeployment, DeploymentChanges, DeploymentCreate, DeploymentScope } from './deployment-types'

export function deploymentsKey(scope: DeploymentScope, workspaceId: string | null) {
  // The install's list is the same for every workspace; a workspace's is its own.
  return ['azure-deployments', scope, scope === 'install' ? null : workspaceId] as const
}

export function useAzureDeployments(scope: DeploymentScope) {
  const queryClient = useQueryClient()
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const path = DEPLOYMENT_PATHS[scope]
  const key = deploymentsKey(scope, workspaceId)
  const refresh = () => {
    void queryClient.invalidateQueries({ queryKey: [...key] })
    void queryClient.invalidateQueries({ queryKey: [...MODEL_CATALOG_KEY] })
    void queryClient.invalidateQueries({ queryKey: ['workspace-models'] })
  }
  const list = useQuery<AzureDeployment[], Error>({
    queryKey: key,
    queryFn: () => apiClient.get<AzureDeployment[]>(path),
    retry: false,
  })
  const add = useMutation<AzureDeployment, Error, DeploymentCreate>({
    mutationFn: (body) => apiClient.post<AzureDeployment>(path, body),
    onSuccess: refresh,
  })
  const change = useMutation<AzureDeployment, Error, { id: number; changes: DeploymentChanges }>({
    mutationFn: ({ id, changes }) => apiClient.patch<AzureDeployment>(`${path}/${id}`, changes),
    onSuccess: refresh,
  })
  const remove = useMutation<unknown, Error, number>({
    mutationFn: (id) => apiClient.delete(`${path}/${id}`),
    onSuccess: refresh,
  })
  return { list, add, change, remove }
}

export type AzureDeploymentsApi = ReturnType<typeof useAzureDeployments>
