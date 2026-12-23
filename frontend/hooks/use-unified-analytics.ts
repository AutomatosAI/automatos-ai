/**
 * Unified Analytics Hooks
 * Consolidated React Query hooks for the unified analytics page.
 * Reuses existing API endpoints and adds new ones for costs, plans, and recommendations.
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { apiClient } from '@/lib/api-client'
import {
  agentRuntimeFacts,
  cacheShare,
  mergeAgentUsage,
  meteredCost,
  routeLabel,
  type ProviderUsage,
  type UsageGroup,
} from '@/lib/analytics-usage'
import { readParts } from './unified-analytics/read-parts'
import { periodFor, unifiedAnalyticsKeys, wsScope } from './unified-analytics/shared'

export { unifiedAnalyticsKeys }
export { useAnalyticsOverview, useChannelActivity, useHeartbeatActivity } from './unified-analytics/overview'
export { useWorkflowAnalytics } from './unified-analytics/missions'
export { useDocumentAnalyticsUnified, useMoreDocuments } from './unified-analytics/documents'
export { usePlanUsage } from './unified-analytics/plan-usage'
export { useRecommendations } from './unified-analytics/recommendations'

// ============= AGENT ANALYTICS =============

interface AgentMemoryStats {
  agent_id: number
  memory_count: number
  avg_importance: number
  total_accesses: number
  memory_types: Record<string, number>
  memory_levels: Record<string, number>
  last_memory_at: string | null
}

export function useAgentAnalytics(days: number = 30) {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.agents(days),
    queryFn: async () => {
      const period = periodFor(days)
      const { data: read, failed, someFailed } = await readParts({
        agents: () => apiClient.getAgents(),
        stats: () => apiClient.getSystemAgentStatistics(),
        memory: () => apiClient.request<AgentMemoryStats[]>('/api/v1/memory/stats/agents'),
        // The period's spend per agent from llm_usage — the cumulative
        // model_usage_stats blob ignored the 7/30/90-day selector entirely.
        usage: () => apiClient.request<UsageGroup[]>(`/api/analytics/llm/usage?period=${period}&group_by=agent`),
      }, 'agents')

      const stats = read.stats
      const agentList = Array.isArray(read.agents) ? read.agents : []
      const memoryList = Array.isArray(read.memory) ? read.memory : []
      const usageRows = mergeAgentUsage(agentList, Array.isArray(read.usage) ? read.usage : [])
      const usageById = new Map(usageRows.map((row) => [row.id, row]))

      const memoryMap = new Map<number, AgentMemoryStats>()
      memoryList.forEach((m) => memoryMap.set(m.agent_id, m))

      return {
        failed,
        someFailed,
        agents: agentList.map((agent: any) => {
          const mem = memoryMap.get(agent.id)
          const usage = usageById.get(agent.id)
          const facts = agentRuntimeFacts(agent)
          return {
            id: agent.id,
            name: agent.name,
            status: agent.status,
            agentType: agent.agent_type,
            successRate: (agent.performance_metrics?.success_rate || 0) * 100,
            avgRunTime: agent.performance_metrics?.avg_execution_time || 0,
            tokensUsed: usage?.tokens || 0,
            cost: usage?.cost || 0,
            cacheReadTokens: usage?.cacheReadTokens || 0,
            errors: usage?.errors || 0,
            llmModel: facts.label,
            runtime: facts.runtime,
            billing: facts.billing,
            totalRequests: usage?.requests || 0,
            lastUsed: agent.model_usage_stats?.last_used_at || agent.updated_at,
            // Memory data
            memoryCount: mem?.memory_count || 0,
            avgImportance: mem?.avg_importance || 0,
            totalAccesses: mem?.total_accesses || 0,
            memoryTypes: mem?.memory_types || {},
            memoryLevels: mem?.memory_levels || {},
            lastMemoryAt: mem?.last_memory_at || null,
          }
        }),
        summary: (() => {
          // Calculate avg success rate from per-agent data (not workflow executions)
          const agentsWithRate = agentList.filter((a: any) => (a.performance_metrics?.success_rate || 0) > 0)
          const avgRate = agentsWithRate.length > 0
            ? (agentsWithRate.reduce((sum: number, a: any) => sum + (a.performance_metrics?.success_rate || 0), 0) / agentsWithRate.length) * 100
            : (stats as any)?.average_performance || 0

          return {
            totalAgents: agentList.length,
            activeAgents: agentList.filter((a: any) => a.status === 'active').length,
            avgSuccessRate: avgRate,
            totalTokens: usageRows.reduce((sum, row) => sum + row.tokens, 0),
            totalCost: usageRows.reduce((sum, row) => sum + row.cost, 0),
            sessionAgents: agentList.filter((a: any) => agentRuntimeFacts(a).runtime === 'cli').length,
          }
        })(),
        ranking: [],
      }
    },
    staleTime: 60000,
  })
}

// ============= LLM & COSTS =============
export function useCostAnalyticsUnified(days: number = 30) {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.costs(days),
    queryFn: async () => {
      const period = periodFor(days)

      const usageBy = (group: string) => () =>
        apiClient.request<UsageGroup[]>(`/api/analytics/llm/usage?period=${period}&group_by=${group}`)
      const { data: read, failed, someFailed } = await readParts({
        summary: () => apiClient.request<any>(`/api/analytics/llm/summary?period=${period}`),
        routes: usageBy('route'),
        providers: usageBy('provider'),
        byAgent: usageBy('agent'),
        lanes: usageBy('request_type'),
        agents: () => apiClient.getAgents(),
      })

      const summary = read.summary
      const agentList = Array.isArray(read.agents) ? read.agents : []
      const routeRows: UsageGroup[] = Array.isArray(read.routes) ? read.routes : []
      const providerRows: UsageGroup[] = Array.isArray(read.providers) ? read.providers : []
      const laneRows: UsageGroup[] = Array.isArray(read.lanes) ? read.lanes : []
      const byAgent = mergeAgentUsage(agentList, Array.isArray(read.byAgent) ? read.byAgent : [])
      const providers: ProviderUsage[] = Array.isArray(summary?.by_provider) ? summary.by_provider : []

      const totalTokens = summary?.total_tokens || 0
      const totalCost = summary?.total_cost || 0
      const totalRequests = summary?.total_requests || 0

      const byModel = routeRows.map((row) => ({
        key: row.key,
        model: row.model_id || row.key,
        label: routeLabel(row),
        provider: row.provider || 'unknown',
        providerLabel: row.provider_label || row.provider || 'unknown',
        billing: row.billing || 'unknown',
        requests: row.request_count || 0,
        inputTokens: row.input_tokens || 0,
        outputTokens: row.output_tokens || 0,
        cacheReadTokens: row.cache_read_tokens || 0,
        totalCost: row.total_cost || 0,
        errors: row.error_count || 0,
        avgLatencyMs: row.avg_latency_ms ?? null,
        avgCostPerRequest: row.request_count > 0 ? (row.total_cost || 0) / row.request_count : 0,
      }))

      const byProvider = providerRows.map((row) => ({
        provider: row.provider || row.key,
        label: row.provider_label || row.label || row.key,
        billing: row.billing || 'unknown',
        requests: row.request_count || 0,
        tokens: row.total_tokens || 0,
        cacheReadTokens: row.cache_read_tokens || 0,
        cost: row.total_cost || 0,
        errors: row.error_count || 0,
        avgLatencyMs: row.avg_latency_ms ?? null,
        share: totalCost > 0 ? (row.total_cost || 0) / totalCost : 0,
        routes: byModel.filter((m) => m.provider === (row.provider || row.key)).length,
      }))

      const byLane = laneRows.map((row) => ({
        lane: row.key,
        requests: row.request_count || 0,
        tokens: row.total_tokens || 0,
        cost: row.total_cost || 0,
        errors: row.error_count || 0,
        avgLatencyMs: row.avg_latency_ms ?? null,
      }))

      const topSpender = byAgent[0]

      return {
        failed,
        someFailed,
        // PRD-292 §4.7: a failed summary is null here, which would read as "no spend"; this says it failed, so a
        // reader can show a dash instead of a 0.
        summaryFailed: summary === null,
        summary: {
          totalTokens,
          totalCost,
          totalRequests,
          meteredCost: meteredCost(providers),
          cacheReadTokens: summary?.cache_read_tokens || 0,
          cacheShare: cacheShare(routeRows),
          errorRate: summary?.error_rate || 0,
          avgLatencyMs: summary?.avg_latency_ms ?? null,
          costPerTask: totalRequests > 0 ? totalCost / totalRequests : 0,
          mostExpensiveAgent: topSpender && (topSpender.cost > 0 || topSpender.tokens > 0) ? {
            name: topSpender.name,
            cost: topSpender.cost,
            tokens: topSpender.tokens,
            model: topSpender.modelLabel,
            billing: topSpender.billing,
          } : null,
        },
        byModel,
        byProvider,
        byLane,
        byAgent,
        costTrend: (summary?.cost_trend || []).map((t: any) => ({
          date: t.date,
          total_cost: t.cost,
        })),
      }
    },
    staleTime: 60000,
  })
}

// ============= OPENROUTER ANALYTICS =============

interface OpenRouterCreditsData {
  total_credits: number
  total_usage: number
}

interface OpenRouterKeyInfoData {
  limit: number | null
  limit_remaining: number | null
  usage_daily: number
  usage_weekly: number
  usage_monthly: number
  is_free_tier: boolean
  rate_limit: Record<string, any>
}

interface OpenRouterSyncResult {
  synced: number
  skipped: number
  error: string | null
}

export function useOpenRouterCredits() {
  return useQuery<OpenRouterCreditsData | null>({
    queryKey: unifiedAnalyticsKeys.openrouterCredits(),
    queryFn: async () => {
      const data = await apiClient.request<OpenRouterCreditsData>(
        '/api/analytics/llm/openrouter/credits'
      ).catch((err: any) => {
        // 404 = no OpenRouter key configured — return null gracefully
        if (err?.message?.includes('404')) return null
        throw err
      })
      return data
    },
    staleTime: 300000, // 5 minutes
  })
}

export function useOpenRouterKeyInfo() {
  return useQuery<OpenRouterKeyInfoData | null>({
    queryKey: unifiedAnalyticsKeys.openrouterKeyInfo(),
    queryFn: async () => {
      const data = await apiClient.request<OpenRouterKeyInfoData>(
        '/api/analytics/llm/openrouter/key-info'
      ).catch((err: any) => {
        if (err?.message?.includes('404')) return null
        throw err
      })
      return data
    },
    staleTime: 60000, // 1 minute
  })
}

export function useTriggerOpenRouterSync() {
  const queryClient = useQueryClient()
  return useMutation<OpenRouterSyncResult, Error>({
    mutationFn: async () => {
      return apiClient.request<OpenRouterSyncResult>(
        '/api/analytics/llm/openrouter/sync',
        { method: 'POST' }
      )
    },
    onSuccess: () => {
      // Invalidate related queries so they refetch with fresh data
      queryClient.invalidateQueries({ queryKey: unifiedAnalyticsKeys.openrouterCredits() })
      queryClient.invalidateQueries({ queryKey: unifiedAnalyticsKeys.openrouterKeyInfo() })
      // The spend, for every range: the totals, and the daily cost, the projections and the comparison under 'llm'.
      queryClient.invalidateQueries({ queryKey: ['unified-analytics', wsScope(), 'costs'] })
      queryClient.invalidateQueries({ queryKey: ['unified-analytics', wsScope(), 'llm'] })
    },
  })
}

// ============= COMPOSIO ANALYTICS =============

interface ComposioAppStats {
  app_name: string
  status: string
  total_actions_used: number
  agent_count: number
  documents_synced: number
  last_used_at: string | null
}

interface ComposioActionEntry {
  action_name: string
  app_name: string
  total_usage_count: number
  agent_count: number
  last_used_at: string | null
}

interface ComposioAgentToolEntry {
  tool_name: string
  app_name: string
  usage_count: number
  enabled: boolean
}

interface ComposioAgentToolMapping {
  agent_id: number
  agent_name: string
  tools: ComposioAgentToolEntry[]
}

export function useComposioApps(days: number = 30) {
  return useQuery<ComposioAppStats[]>({
    queryKey: unifiedAnalyticsKeys.composioApps(days),
    queryFn: async () => {
      return apiClient.request<ComposioAppStats[]>(
        `/api/analytics/composio/apps?days=${days}`
      )
    },
    staleTime: 60000, // 1 minute
  })
}

export function useComposioActions(days: number = 30) {
  return useQuery<ComposioActionEntry[]>({
    queryKey: unifiedAnalyticsKeys.composioActions(days),
    queryFn: async () => {
      return apiClient.request<ComposioActionEntry[]>(
        `/api/analytics/composio/actions?days=${days}`
      )
    },
    staleTime: 60000, // 1 minute
  })
}

export function useComposioAgentTools(days: number = 30) {
  return useQuery<ComposioAgentToolMapping[]>({
    queryKey: unifiedAnalyticsKeys.composioAgentTools(days),
    queryFn: async () => {
      return apiClient.request<ComposioAgentToolMapping[]>(
        `/api/analytics/composio/agent-tools?days=${days}`
      )
    },
    staleTime: 60000, // 1 minute
  })
}

// ============= COMPOSIO API MONITORING =============

export interface ComposioExecStats {
  total_executions: number
  success_count: number
  error_count: number
  timeout_count: number
  success_rate: number
  error_rate: number
  avg_latency_ms: number
  p50_latency_ms: number | null
  p95_latency_ms: number | null
  max_latency_ms: number | null
  cache_hit_rate: number
  unique_actions: number
  unique_apps: number
}

export interface ComposioActionPerformance {
  action_name: string
  app_name: string
  total_calls: number
  success_count: number
  error_count: number
  error_rate: number
  avg_latency_ms: number
  max_latency_ms: number
  cache_hit_rate: number
  last_executed: string | null
}

export interface ComposioDailyVolume {
  date: string
  total: number
  successes: number
  errors: number
  avg_latency_ms: number
}

export interface ComposioRecentExecution {
  id: number
  agent_name: string | null
  app_name: string
  action_name: string
  status: string
  execution_time_ms: number | null
  error_message: string | null
  cache_hit: boolean
  executed_at: string | null
}

export interface ComposioErrorBreakdown {
  error_code: string | null
  error_message: string
  count: number
  last_seen: string | null
  app_name: string
  action_name: string
}

export function useComposioExecStats(days: number = 30) {
  return useQuery<ComposioExecStats>({
    queryKey: unifiedAnalyticsKeys.composioExecStats(days),
    queryFn: () => apiClient.request<ComposioExecStats>(`/api/analytics/composio/execution-stats?days=${days}`),
    staleTime: 60000,
  })
}

export function useComposioPerformance(days: number = 30) {
  return useQuery<ComposioActionPerformance[]>({
    queryKey: unifiedAnalyticsKeys.composioPerformance(days),
    queryFn: () => apiClient.request<ComposioActionPerformance[]>(`/api/analytics/composio/performance-by-action?days=${days}`),
    staleTime: 60000,
  })
}

export function useComposioDailyVolume(days: number = 30) {
  return useQuery<ComposioDailyVolume[]>({
    queryKey: unifiedAnalyticsKeys.composioDailyVolume(days),
    queryFn: () => apiClient.request<ComposioDailyVolume[]>(`/api/analytics/composio/daily-volume?days=${days}`),
    staleTime: 60000,
  })
}

export function useComposioRecentExecs() {
  return useQuery<ComposioRecentExecution[]>({
    queryKey: unifiedAnalyticsKeys.composioRecentExecs(),
    queryFn: () => apiClient.request<ComposioRecentExecution[]>('/api/analytics/composio/recent-executions?limit=20'),
    staleTime: 30000, // 30s for live-ish monitoring
  })
}

export function useComposioErrors(days: number = 30) {
  return useQuery<ComposioErrorBreakdown[]>({
    queryKey: unifiedAnalyticsKeys.composioErrors(days),
    queryFn: () => apiClient.request<ComposioErrorBreakdown[]>(`/api/analytics/composio/error-breakdown?days=${days}`),
    staleTime: 60000,
  })
}

// ============= MODEL COMPARISON =============

interface ModelComparisonItem {
  model_id: string
  display_name: string
  provider: string
  provider_label?: string | null
  billing?: string | null
  input_cost_per_1k: number | null
  output_cost_per_1k: number | null
  context_window: number | null
  total_requests: number
  total_tokens: number
  total_cost: number
  avg_latency_ms: number | null
  error_rate: number
  success_rate: number
}

export function useModelComparison(modelIds: string[], period: string = '30d') {
  return useQuery<ModelComparisonItem[]>({
    queryKey: unifiedAnalyticsKeys.modelComparison(modelIds, period),
    queryFn: async () => {
      const ids = modelIds.join(',')
      return apiClient.request<ModelComparisonItem[]>(
        `/api/analytics/llm/comparison?model_ids=${encodeURIComponent(ids)}&period=${period}`
      )
    },
    enabled: modelIds.length > 0,
    staleTime: 60000, // 1 minute
  })
}

// ============= COST PROJECTIONS =============

interface ProjectedItem {
  key: string
  projected_monthly_cost: number
  current_period_cost: number
  current_period_tokens?: number
  label?: string | null
  model_id?: string | null
  provider?: string | null
  provider_label?: string | null
  billing?: string | null
}

interface CostProjectionData {
  current_period_cost: number
  daily_average: number
  projected_monthly: number
  change_percent: number | null
  projected_by_model: ProjectedItem[]
  projected_by_provider: ProjectedItem[]
}

export function useCostProjections(period: string = '30d') {
  return useQuery<CostProjectionData>({
    queryKey: unifiedAnalyticsKeys.costProjections(period),
    queryFn: async () => {
      return apiClient.request<CostProjectionData>(
        `/api/analytics/llm/projections?period=${period}`
      )
    },
    staleTime: 60000, // 1 minute
  })
}

// ============= DAILY COST BY MODEL (multi-line chart) =============

export interface DailyRouteFacts {
  key: string
  model_id: string
  provider: string
  provider_label: string
  billing: string
  label: string
  total_cost: number
  total_tokens: number
  request_count: number
}

interface DailyCostByModelData {
  /** Series keys: ``<model>@<provider>`` — one line per ROUTE */
  models: string[]
  routes: DailyRouteFacts[]
  series: Record<string, any>[]
}

export function useDailyCostByModel(period: string = '30d') {
  return useQuery<DailyCostByModelData>({
    queryKey: unifiedAnalyticsKeys.dailyCostByModel(period),
    queryFn: () => apiClient.request<DailyCostByModelData>(
      `/api/analytics/llm/costs/daily-by-model?period=${period}`
    ),
    staleTime: 60000,
  })
}

// ============= ADMIN: COST ANALYTICS =============

interface AdminWorkspaceCostEntry {
  workspace_id: string
  workspace_name: string
  plan: string
  total_cost: number
  total_tokens: number
  total_requests: number
  top_model: string | null
}

interface AdminCostBreakdown {
  key: string
  input_cost: number
  output_cost: number
  total_cost: number
  request_count: number
}

interface AdminDailyCostTrend {
  date: string
  cost: number
  requests: number
}

interface AdminCostAnalyticsData {
  total_platform_cost: number
  total_tokens: number
  total_requests: number
  cost_by_workspace: AdminWorkspaceCostEntry[]
  cost_by_provider: AdminCostBreakdown[]
  daily_cost_trend: AdminDailyCostTrend[]
}

export function useAdminCostAnalytics(period: string = '30d', options?: { enabled?: boolean }) {
  return useQuery<AdminCostAnalyticsData>({
    queryKey: ['unified-analytics', wsScope(), 'admin', 'costs', period],
    enabled: options?.enabled ?? true,
    queryFn: async () => {
      // A failed read throws: the agents' own totals below are not the platform's cost.
      const backendData = await apiClient.request<AdminCostAnalyticsData>(
        `/api/admin/analytics/costs?period=${period}`
      )

      // If backend returned real data with actual costs, use it
      if (backendData?.total_platform_cost > 0) {
        return backendData
      }

      // No cost booked: build from agent model_usage_stats
      const agents = await apiClient.getAgents().catch(() => null)
      if (!Array.isArray(agents)) return backendData
      const agentList = agents
      const totalCost = agentList.reduce((sum: number, a: any) => sum + (a.model_usage_stats?.total_cost || 0), 0)
      const totalTokens = agentList.reduce((sum: number, a: any) => sum + (a.model_usage_stats?.total_tokens || 0), 0)
      const totalRequests = agentList.reduce((sum: number, a: any) => sum + (a.model_usage_stats?.total_requests || 0), 0)

      // Build provider breakdown from agent model configs
      const providerMap: Record<string, { cost: number; requests: number }> = {}
      agentList.forEach((a: any) => {
        const provider = a.agent_model_config?.provider || 'unknown'
        if (!providerMap[provider]) providerMap[provider] = { cost: 0, requests: 0 }
        providerMap[provider].cost += a.model_usage_stats?.total_cost || 0
        providerMap[provider].requests += a.model_usage_stats?.total_requests || 0
      })

      return {
        total_platform_cost: totalCost,
        total_tokens: totalTokens,
        total_requests: totalRequests,
        cost_by_workspace: [],
        cost_by_provider: Object.entries(providerMap)
          .filter(([, d]) => d.cost > 0)
          .map(([key, d]) => ({
            key,
            input_cost: 0,
            output_cost: 0,
            total_cost: d.cost,
            request_count: d.requests,
          })),
        daily_cost_trend: [],
      } as AdminCostAnalyticsData
    },
    staleTime: 120000, // 2 minutes
  })
}

// ============= ADMIN: COMPREHENSIVE DASHBOARD =============

interface AdminDashboardData {
  overview: {
    total_cost: number
    total_tokens: number
    total_requests: number
    total_workspaces: number
    daily_average: number
    projected_monthly: number
  }
  byok_split: {
    platform_cost: number
    platform_requests: number
    byok_cost: number
    byok_requests: number
  }
  workspaces: Array<{
    id: string
    name: string
    plan: string
    is_personal: boolean
    created_at: string | null
    agents: number
    recipes: number
    executions: number
    cost: number
    tokens: number
    requests: number
  }>
  models: Array<{
    key: string
    model_id: string
    provider: string
    provider_label: string
    billing: string
    label: string
    cost: number
    tokens: number
    requests: number
    workspace_count: number
  }>
  daily_by_provider: {
    providers: string[]
    labels: Record<string, string>
    series: Record<string, any>[]
  }
}

export function useAdminDashboard(period: string = '30d', options?: { enabled?: boolean }) {
  return useQuery<AdminDashboardData>({
    queryKey: unifiedAnalyticsKeys.adminDashboard(period),
    enabled: options?.enabled ?? true,
    queryFn: () => apiClient.request<AdminDashboardData>(
      `/api/admin/analytics/dashboard?period=${period}`
    ),
    staleTime: 60000,
  })
}

// ============= ADMIN: CROSS-WORKSPACE =============
export function useAdminWorkspaceAnalytics(days: number = 30, options?: { enabled?: boolean }) {
  const period = periodFor(days)
  return useQuery({
    queryKey: unifiedAnalyticsKeys.adminWorkspaces(days),
    enabled: options?.enabled ?? true,
    queryFn: async () => {
      const data = await apiClient.request<{
        overview: {
          total_cost: number
          total_tokens: number
          total_requests: number
          total_workspaces: number
          daily_average: number
          projected_monthly: number
        }
        workspaces: Array<{
          id: string
          name: string
          plan: string
          is_personal: boolean
          created_at: string | null
          agents: number
          recipes: number
          executions: number
          cost: number
          tokens: number
          requests: number
        }>
      }>(`/api/admin/analytics/dashboard?period=${period}`)

      const overview = data.overview
      return {
        platformSummary: {
          totalWorkspaces: overview.total_workspaces,
          totalUsers: overview.total_workspaces,
          totalApiCalls: overview.total_requests,
          totalTokens: overview.total_tokens,
          totalCost: overview.total_cost,
          dailyAverage: overview.daily_average,
          projectedMonthly: overview.projected_monthly,
        },
        workspaces: data.workspaces.map((ws) => ({
          id: ws.id,
          name: ws.name,
          plan: ws.plan,
          users: 1,
          agents: ws.agents,
          workflows: ws.recipes,
          executions: ws.executions,
          apiCalls: ws.requests,
          tokens: ws.tokens,
          cost: ws.cost,
          status: 'active' as const,
        })),
      }
    },
    staleTime: 120000,
  })
}
