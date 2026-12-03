'use client'

/**
 * PRD-290 §4.3 (US-104) — Summary (success rate, tasks done, average response), Tasks (completed, failed) and
 * Usage (tokens, cost, average tokens per task, requests), from the performance read the old Details popup used.
 * Uptime, memory, CPU and the "Current workload" card are left out: nothing measures them (D6, D14).
 */
import { useAgentPerformance } from '@/hooks/use-agent-api'
import {
  AVERAGE_RESPONSE, AVERAGE_TOKENS, COMPLETED, FAILED, PERFORMANCE_FAILED, SUCCESS_RATE, SUMMARY_HEADING,
  TASKS_DONE, TASKS_HEADING, TOTAL_COST, TOTAL_REQUESTS, TOTAL_TOKENS, USAGE_HEADING,
} from './activity-copy'
import {
  formatCompact, formatCost, formatCount, formatPercent, formatSeconds, readPerformance, type PerformanceNumbers,
} from './performance-model'
import { ActivitySection, SectionFailed, SectionLoading, StatGrid, type Stat } from './section-parts'

const FAILED_TONE = 'text-destructive'

function summaryStats(n: PerformanceNumbers): readonly Stat[] {
  return [
    { label: SUCCESS_RATE, value: formatPercent(n.successRate) },
    { label: TASKS_DONE, value: formatCount(n.tasksDone) },
    { label: AVERAGE_RESPONSE, value: formatSeconds(n.averageResponseSeconds) },
  ]
}

function taskStats(n: PerformanceNumbers): readonly Stat[] {
  return [
    { label: COMPLETED, value: formatCount(n.completed) },
    { label: FAILED, value: formatCount(n.failed), tone: n.failed ? FAILED_TONE : undefined },
  ]
}

function usageStats(n: PerformanceNumbers): readonly Stat[] {
  return [
    { label: TOTAL_TOKENS, value: formatCompact(n.totalTokens) },
    { label: TOTAL_COST, value: formatCost(n.totalCost) },
    { label: AVERAGE_TOKENS, value: formatCount(n.averageTokensPerTask) },
    { label: TOTAL_REQUESTS, value: formatCount(n.totalRequests) },
  ]
}

export function PerformanceSections({ agentId }: { agentId: number }) {
  const { data, error, isLoading, refetch } = useAgentPerformance(String(agentId))

  if (error) {
    return (
      <ActivitySection id="summary" heading={SUMMARY_HEADING}>
        <SectionFailed message={PERFORMANCE_FAILED} error={error} onRetry={() => void refetch()} />
      </ActivitySection>
    )
  }
  if (isLoading || data === undefined) {
    return (
      <ActivitySection id="summary" heading={SUMMARY_HEADING}>
        <SectionLoading />
      </ActivitySection>
    )
  }

  const numbers = readPerformance(data)
  return (
    <ActivitySection id="summary" heading={SUMMARY_HEADING}>
      <StatGrid stats={summaryStats(numbers)} />
      <div className="grid grid-cols-1 gap-3 md:grid-cols-[1fr_2fr]">
        <StatGrid label={TASKS_HEADING} stats={taskStats(numbers)} />
        <StatGrid label={USAGE_HEADING} stats={usageStats(numbers)} />
      </div>
    </ActivitySection>
  )
}
