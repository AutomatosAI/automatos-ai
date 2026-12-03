/**
 * Model API Hooks (PRD-15)
 * ========================
 *
 * An agent's model configuration and its save. PRD-287 US-303: choosing a model reads the catalogue
 * through components/models/; the old discovery, recommendation and cost hooks went with the old picker,
 * and the workspace's added models with Settings → Models (US-304), which reads the catalogue too.
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'

/**
 * Get agent's model configuration
 */
export function useAgentModelConfig(agentId: number | null) {
  return useQuery({
    queryKey: ['agent-model-config', agentId],
    queryFn: async () => {
      if (!agentId) throw new Error('Agent ID is required')
      const response = await apiClient.request(`/api/agents/${agentId}/model-config`)
      return response
    },
    enabled: !!agentId,
  })
}

/**
 * Update agent's model configuration
 */
export function useUpdateAgentModelConfig() {
  const queryClient = useQueryClient()

  return useMutation({
    mutationFn: async ({ agentId, modelConfig }: { agentId: number; modelConfig: Record<string, any> }) => {
      const response = await apiClient.request(`/api/agents/${agentId}/model-config`, {
        method: 'PUT',
        body: JSON.stringify(modelConfig),
      })
      return response
    },
    onSuccess: (_, variables) => {
      // Invalidate agent model config cache
      queryClient.invalidateQueries({ queryKey: ['agent-model-config', variables.agentId] })
      queryClient.invalidateQueries({ queryKey: ['agents'] })
    },
  })
}
