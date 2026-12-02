/**
 * Model API Hooks (PRD-15)
 * ========================
 *
 * The workspace's added models (read by Settings' own-server dialog), and an agent's model
 * configuration and its save. PRD-287 US-303: choosing a model reads the catalogue through
 * components/models/; the old discovery, recommendation and cost hooks went with the old picker.
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import { useWorkspace } from '@/hooks/use-workspace'

// Types
export interface ModelInfo {
  id: number
  provider: string
  /** PRD-236 W1: the route that serves this row (openrouter, nvidia, openai…). */
  serving_provider?: string
  serving_provider_label?: string
  route_label?: string
  is_free?: boolean
  /** False: the catalogue has no price for this route. It is not free. */
  price_known?: boolean
  price_tier?: string
  key_available?: boolean
  sourcing?: string
  model_id: string
  display_name: string
  model_family: string
  context_window: number
  max_output_tokens: number
  input_cost_per_1k: number
  output_cost_per_1k: number
  capabilities: Record<string, string>
  recommended_for: string[]
  supports_functions: boolean
  supports_vision: boolean
  supports_streaming: boolean
  status: string
  description?: string
  tier?: string
  category?: string
  tags?: string[]
  is_featured?: boolean
  is_default?: boolean
}

/**
 * PRD-54: the workspace's added models (`GET /api/marketplace/llm/installed`), read by Settings'
 * own-server models dialog.
 */
export function useWorkspaceModels(options?: { enabled?: boolean }) {
  const { workspaceId } = useWorkspace()
  return useQuery<ModelInfo[]>({
    queryKey: ['workspace-models', workspaceId],
    queryFn: async () => {
      const response = await apiClient.get('/api/marketplace/llm/installed')
      return response
    },
    staleTime: 5 * 60 * 1000,
    enabled: (options?.enabled ?? true) && !!workspaceId,
  })
}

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
