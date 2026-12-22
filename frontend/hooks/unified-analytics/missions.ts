import { useQuery } from '@tanstack/react-query'

import { apiClient } from '@/lib/api-client'
import type { UsageGroup } from '@/lib/analytics-usage'
import { missionFigures, type MissionStats } from './mission-numbers'
import { readParts } from './read-parts'
import { periodFor, unifiedAnalyticsKeys } from './shared'

const FRESH_FOR_MS = 60_000
/** The most one page of the Missions list may hold. */
const LISTED_MISSIONS = 100
const LISTED_PLAYBOOKS = 100
const MISSION_SPEND_PREFIX = 'mission:'
const MS_PER_SECOND = 1000
/** A row whose Mission has not finished has no success to show. */
const NOT_FINISHED = -1

interface MissionAnswerRow {
  readonly id: string | number
  readonly goal?: string | null
  readonly state: string
  readonly tokens_used?: number | null
  readonly created_at?: string | null
  readonly started_at?: string | null
  readonly completed_at?: string | null
}

interface WorkflowAnswerRow {
  readonly id: string | number
  readonly name: string
  readonly status?: string
  readonly execution_count?: number
  readonly success_rate?: number
  readonly avg_duration?: string
  readonly total_tokens?: number
  readonly total_cost?: number
  readonly last_executed_at?: string | null
  readonly updated_at?: string | null
}

interface PlaybookAnswerRow {
  readonly id: number
  readonly template_id?: string
  readonly name: string
  readonly description?: string | null
  readonly use_count?: number
  readonly success_rate?: number
  readonly quality_score?: number | null
  readonly steps?: readonly unknown[] | null
  readonly tags?: string[] | null
  readonly last_used_at?: string | null
  readonly created_at?: string | null
  readonly is_system?: boolean
  readonly is_featured?: boolean
}

interface PlaybookStats {
  readonly overview?: {
    readonly total_recipes?: number
    readonly total_executions?: number
    readonly avg_quality_score?: number
    readonly avg_success_rate?: number
  }
}

/** What each Mission's tasks spent: the usage rows tagged `mission:<id>`. */
function spendByMission(groups: UsageGroup[] | null): ReadonlyMap<string, UsageGroup> {
  return new Map((Array.isArray(groups) ? groups : [])
    .filter((group) => group.key.startsWith(MISSION_SPEND_PREFIX))
    .map((group) => [group.key.slice(MISSION_SPEND_PREFIX.length), group] as const))
}

function durationOf(mission: MissionAnswerRow): string {
  if (!mission.started_at || !mission.completed_at) return '0s'
  const ms = new Date(mission.completed_at).getTime() - new Date(mission.started_at).getTime()
  return ms > 0 ? `${Math.round(ms / MS_PER_SECOND)}s` : '0s'
}

function successOf(state: string): number {
  if (state === 'completed') return 100
  return state === 'failed' ? 0 : NOT_FINISHED
}

function missionRow(mission: MissionAnswerRow, spend: UsageGroup | undefined) {
  return {
    id: `mission-${mission.id}`,
    name: mission.goal || 'Untitled Mission',
    status: mission.state,
    totalRuns: 1,
    successRate: successOf(mission.state),
    avgDuration: durationOf(mission),
    tokensUsed: spend?.total_tokens || mission.tokens_used || 0,
    cost: spend?.total_cost || 0,
    lastRun: mission.completed_at || mission.started_at || mission.created_at,
    source: 'mission' as const,
  }
}

function workflowRow(workflow: WorkflowAnswerRow) {
  return {
    id: workflow.id,
    name: workflow.name,
    status: workflow.status,
    totalRuns: workflow.execution_count || 0,
    successRate: workflow.success_rate || 0,
    avgDuration: workflow.avg_duration || '0s',
    tokensUsed: workflow.total_tokens || 0,
    cost: workflow.total_cost || 0,
    lastRun: workflow.last_executed_at || workflow.updated_at,
    source: 'workflow' as const,
  }
}

function playbookRow(playbook: PlaybookAnswerRow) {
  return {
    id: playbook.id,
    templateId: playbook.template_id,
    name: playbook.name,
    description: playbook.description || '',
    useCount: playbook.use_count || 0,
    successRate: playbook.success_rate || 0,
    qualityScore: playbook.quality_score,
    stepsCount: playbook.steps?.length || 0,
    tags: playbook.tags || [],
    lastUsedAt: playbook.last_used_at,
    createdAt: playbook.created_at,
    isSystem: playbook.is_system || false,
    isFeatured: playbook.is_featured || false,
  }
}

function playbookRows(answer: unknown): PlaybookAnswerRow[] {
  if (Array.isArray(answer)) return answer
  const items = (answer as { items?: unknown } | null)?.items
  return Array.isArray(items) ? items : []
}

function playbookFigures(stats: PlaybookStats | null, listed: number) {
  return {
    totalRecipes: stats?.overview?.total_recipes ?? listed,
    totalExecutions: stats?.overview?.total_executions ?? 0,
    avgQualityScore: stats?.overview?.avg_quality_score ?? 0,
    avgSuccessRate: stats?.overview?.avg_success_rate ?? 0,
  }
}

/**
 * The Missions tab: the workspace's Mission numbers for the period (`missions`), the latest Missions as rows with
 * the runs of legacy workflows (`workflows`), and the Playbooks with their own run count (`recipes`,
 * `recipeSummary`). `failed` names the reads that did not answer.
 */
export function useWorkflowAnalytics(days: number = 30) {
  return useQuery({
    queryKey: unifiedAnalyticsKeys.workflows(days),
    queryFn: async () => {
      const period = periodFor(days)
      const { data, failed, someFailed } = await readParts({
        workflows: () => apiClient.getWorkflows(),
        workflowStats: () => apiClient.getWorkflowStatsDashboard(),
        playbooks: () => apiClient.listWorkflowRecipes({ limit: LISTED_PLAYBOOKS }),
        playbookStats: () => apiClient.request<PlaybookStats>('/api/workflow-recipes/stats/dashboard'),
        missions: () => apiClient.request<{ missions?: MissionAnswerRow[]; total?: number }>(
          `/api/missions?limit=${LISTED_MISSIONS}`),
        missionStats: () => apiClient.request<MissionStats>(`/api/missions/stats?period=${period}`),
        spend: () => apiClient.request<UsageGroup[]>(`/api/analytics/llm/usage?period=${period}&group_by=execution`),
      })
      const workflows: WorkflowAnswerRow[] = Array.isArray(data.workflows) ? data.workflows : []
      const spend = spendByMission(data.spend)
      const listed = data.missions?.missions ?? []
      const recipes = playbookRows(data.playbooks).map(playbookRow)

      return {
        failed,
        someFailed,
        missions: missionFigures(data.missionStats),
        /** How many of all the workspace's Missions the rows below hold: the latest ones, whatever their date. */
        listed: { shown: listed.length, total: data.missions?.total ?? listed.length },
        workflows: [
          ...workflows.map(workflowRow),
          ...listed.map((mission) => missionRow(mission, spend.get(String(mission.id)))),
        ],
        stats: data.workflowStats,
        recipes,
        recipeSummary: playbookFigures(data.playbookStats, recipes.length),
      }
    },
    staleTime: FRESH_FOR_MS,
  })
}
