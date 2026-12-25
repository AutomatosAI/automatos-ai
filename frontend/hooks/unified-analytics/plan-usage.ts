import { useQuery, useQueryClient } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import { documentFigures, DOCUMENTS_LABEL, notCounting, readDocumentTotals } from './documents'
import { readParts } from './read-parts'
import { readRoster } from './roster'
import { unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 120_000
const BYTES_PER_GB = 1024 * 1024 * 1024
const SHOWN_DECIMALS = 2

export interface PlanUsageItem {
  /** null: the figure could not be read. */
  readonly used: number | null
  readonly limit: number | null
  readonly label: string
  /** What the figure leaves out, when it leaves something out. */
  readonly note?: string
}

/** What the workspace uses of its plan. No limits are set in the pilot. */
export function usePlanUsage() {
  const queryClient = useQueryClient()
  return useQuery({
    queryKey: unifiedAnalyticsKeys.planUsage(),
    queryFn: async () => {
      const { data, failed, someFailed } = await readParts({
        agents: () => readRoster(queryClient),
        // The list's own total: every Mission the Assignments page can list, not one page of them (PRD-315 3.2).
        missions: () => apiClient.request<{ total?: number }>('/api/missions?limit=1'),
        documents: readDocumentTotals,
        // 30-day LLM calls and tokens from llm_usage: the per-agent totals undercounted both.
        spend: () => apiClient.request<{ total_tokens?: number; total_requests?: number }>(
          '/api/analytics/llm/summary?period=30d'),
      })
      const documents = documentFigures(data.documents)
      const item = (label: string, unread: boolean, used: number | undefined): PlanUsageItem =>
        ({ label, used: unread ? null : used ?? 0, limit: null })

      return {
        planName: 'Pilot',
        planTier: 'pilot',
        someFailed,
        usage: {
          agents: item('Agents', failed.agents, Array.isArray(data.agents) ? data.agents.length : 0),
          missions: item('Missions', failed.missions, data.missions?.total),
          documents: { ...item(DOCUMENTS_LABEL, failed.documents, documents.total), note: notCounting(documents.agentOutputs) },
          storageGb: item('Storage (GB)', failed.documents, Number((documents.storageBytes / BYTES_PER_GB).toFixed(SHOWN_DECIMALS))),
          apiCalls: item('LLM Calls (30 days)', failed.spend, data.spend?.total_requests),
          tokens: item('Tokens (30 days)', failed.spend, data.spend?.total_tokens),
        },
      }
    },
    staleTime: FRESH_FOR_MS,
  })
}
