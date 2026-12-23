/** What the unified analytics hooks share: their cache keys and the period names the server takes. */
import { getAdminWorkspaceOverride } from '@/lib/api-client'

/** The backend period for a day count (the page's 7/30/90-day selector). */
export function periodFor(days: number): string {
  return days <= 1 ? '24h' : days <= 7 ? '7d' : days <= 30 ? '30d' : '90d'
}

/** The same period in words: "last 24 hours", "last 30 days". */
export function periodWords(days: number): string {
  return days <= 1 ? 'last 24 hours' : `last ${days} days`
}

// Workspace scope for cache correctness: when admin switches workspace,
// cached data for workspace A must not bleed into workspace B.
export function wsScope() {
  return getAdminWorkspaceOverride() || 'own'
}

// ============= QUERY KEYS =============
// All keys are functions (or thunks) so wsScope() is called at query time, not module load time.
export const unifiedAnalyticsKeys = {
  overview: (days: number) => ['unified-analytics', wsScope(), 'overview', days] as const,
  heartbeats: () => ['unified-analytics', wsScope(), 'heartbeats'] as const,
  channels: () => ['unified-analytics', wsScope(), 'channels'] as const,
  agents: (days: number) => ['unified-analytics', wsScope(), 'agents', days] as const,
  workflows: (days: number) => ['unified-analytics', wsScope(), 'workflows', days] as const,
  documents: (days: number) => ['unified-analytics', wsScope(), 'documents', days] as const,
  moreDocuments: () => ['unified-analytics', wsScope(), 'documents', 'more'] as const,
  costs: (days: number) => ['unified-analytics', wsScope(), 'costs', days] as const,
  recommendations: () => ['unified-analytics', wsScope(), 'recommendations'] as const,
  planUsage: () => ['unified-analytics', wsScope(), 'plan-usage'] as const,
  adminWorkspaces: (days: number) => ['unified-analytics', wsScope(), 'admin', 'workspaces', days] as const,
  openrouterCredits: () => ['unified-analytics', wsScope(), 'openrouter', 'credits'] as const,
  openrouterKeyInfo: () => ['unified-analytics', wsScope(), 'openrouter', 'key-info'] as const,
  composioApps: (days: number) => ['unified-analytics', wsScope(), 'composio', 'apps', days] as const,
  composioActions: (days: number) => ['unified-analytics', wsScope(), 'composio', 'actions', days] as const,
  composioAgentTools: (days: number) => ['unified-analytics', wsScope(), 'composio', 'agent-tools', days] as const,
  composioExecStats: (days: number) => ['unified-analytics', wsScope(), 'composio', 'exec-stats', days] as const,
  composioPerformance: (days: number) => ['unified-analytics', wsScope(), 'composio', 'performance', days] as const,
  composioDailyVolume: (days: number) => ['unified-analytics', wsScope(), 'composio', 'daily-volume', days] as const,
  composioRecentExecs: () => ['unified-analytics', wsScope(), 'composio', 'recent-execs'] as const,
  composioErrors: (days: number) => ['unified-analytics', wsScope(), 'composio', 'errors', days] as const,
  modelComparison: (modelIds: string[], period: string) => ['unified-analytics', wsScope(), 'llm', 'comparison', modelIds, period] as const,
  costProjections: (period: string) => ['unified-analytics', wsScope(), 'llm', 'projections', period] as const,
  dailyCostByModel: (period: string) => ['unified-analytics', wsScope(), 'llm', 'daily-by-model', period] as const,
  adminDashboard: (period: string) => ['unified-analytics', wsScope(), 'admin', 'dashboard', period] as const,
}
