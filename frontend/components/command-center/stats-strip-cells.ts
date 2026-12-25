/**
 * PRD-292 §4.7–§4.9 — the cards of the workforce strip (`stats-strip.tsx`), built from its reads. The folded line
 * (`numbers-line.tsx`) says two of the same numbers, from the same reads.
 *
 * Windows (§4.9): WORKING, AGENTS, QUEUE and ATTENTION count what is true now (work in flight, tickets waiting, the
 * Needs-you total, which has no period: F246), so they say "now". CACHE-HIT and $/REQ follow the page's period: the
 * spend summary is read over the same window, and with no request in it they have no data (PRD-315 4.9).
 */
import type { ActivityStats } from '@/hooks/use-activity-api'
import type { NeedsYou } from '@/hooks/use-needs-you'
import { NUMBER_CARD_HREFS } from '@/lib/command-center/number-links'

import { COSTS_HREF } from './costs-link'
import { DASH, FAILED_VALUE, FOLLOWS_PERIOD, NOW, unlessFailed, type CardRead, type NumberCell } from './number-card'

type WorkforceStats = Pick<ActivityStats, 'working_now' | 'agents_active' | 'tasks_in_queue'>

export interface WorkforceReads {
  readonly stats: CardRead<WorkforceStats>
  readonly needsYou: CardRead<Pick<NeedsYou, 'total'>>
  readonly heartbeats: CardRead<{ heartbeats?: ReadonlyArray<{ enabled: boolean }> }>
}

/** What the spend cards read from the unified cost analytics. */
export interface CostRead {
  /** The spend summary's read failed; the hook then answers zeros (hooks/unified-analytics/cost-headline.ts). */
  readonly summaryFailed?: boolean
  readonly summary?: {
    readonly totalCost?: number
    readonly totalRequests?: number
    readonly cacheShare?: number
    readonly cacheReadTokens?: number
  }
  readonly costTrend?: ReadonlyArray<{ total_cost: number }>
}

/** How many points of the cost trend the $/REQ sparkline draws. */
const SPARK_POINTS = 10

function workingCell(stats: CardRead<WorkforceStats>): NumberCell {
  const working = stats.data?.working_now ?? 0
  return unlessFailed(stats, {
    label: 'WORKING',
    value: String(working),
    tone: working > 0 ? 'ok' : 'muted',
    delta: working > 0 ? 'running' : 'idle',
    window: NOW,
    href: NUMBER_CARD_HREFS.working,
  })
}

function agentsCell(stats: CardRead<WorkforceStats>, heartbeats: WorkforceReads['heartbeats']): NumberCell {
  const scheduled = heartbeats.isError
    ? FAILED_VALUE
    : String(heartbeats.data?.heartbeats?.filter((h) => h.enabled).length ?? 0)
  return unlessFailed(stats, {
    label: 'AGENTS',
    value: String(stats.data?.agents_active ?? 0),
    tone: 'info',
    delta: `${scheduled} scheduled`,
    window: NOW,
    href: NUMBER_CARD_HREFS.agents,
  })
}

function queueCell(stats: CardRead<WorkforceStats>): NumberCell {
  const queue = stats.data?.tasks_in_queue ?? 0
  return unlessFailed(stats, {
    label: 'QUEUE',
    value: String(queue),
    tone: queue > 0 ? 'warn' : 'muted',
    delta: queue > 0 ? `${queue} in queue` : '0 high',
    window: NOW,
    href: NUMBER_CARD_HREFS.queue,
  })
}

function attentionCell(needsYou: WorkforceReads['needsYou']): NumberCell {
  const attn = needsYou.data?.total ?? 0
  return unlessFailed(needsYou, {
    label: 'ATTENTION',
    value: String(attn),
    tone: attn > 0 ? 'err' : 'muted',
    delta: attn > 0 ? 'needs you' : '0 open',
    window: NOW,
    href: NUMBER_CARD_HREFS.needsYou,
  })
}

/** The four workforce numbers: working, agents, queue, needs you. */
export function workforceCells(reads: WorkforceReads): NumberCell[] {
  return [
    workingCell(reads.stats),
    agentsCell(reads.stats, reads.heartbeats),
    queueCell(reads.stats),
    attentionCell(reads.needsYou),
  ]
}

function formatTokens(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M tok`
  if (n >= 1_000) return `${Math.round(n / 1_000)}k tok`
  return `${n} tok`
}

/** The summary answered, and no request was made in its window. */
function noRequests(cost: CardRead<CostRead>): boolean {
  return cost.data?.summary !== undefined && !cost.data.summary.totalRequests
}

/** CACHE-HIT: the share of input tokens the providers served from prompt cache (PRD-231). */
function cacheHitCell(cost: CardRead<CostRead>, href: string | null): NumberCell {
  const summary = cost.data?.summary
  const share = summary?.cacheShare ?? 0
  const requests = summary?.totalRequests ?? 0
  const emptyValue = requests ? '0%' : DASH
  const emptyDelta = requests ? 'no cached reads' : 'no requests'
  return unlessFailed(cost, {
    label: 'CACHE-HIT',
    value: share > 0 ? `${Math.round(share * 100)}%` : emptyValue,
    tone: share > 0 ? 'ok' : 'muted',
    delta: share > 0 ? `${formatTokens(summary?.cacheReadTokens ?? 0)} cached` : emptyDelta,
    window: FOLLOWS_PERIOD,
    href,
    noData: noRequests(cost),
  })
}

/** $/REQ: spend over requests, with the cost trend as a sparkline. A dash is never drawn in a healthy colour. */
function costPerRequestCell(cost: CardRead<CostRead>, href: string | null): NumberCell {
  const totalCost = cost.data?.summary?.totalCost ?? 0
  const requests = cost.data?.summary?.totalRequests ?? 0
  const value = totalCost && requests ? `$${(totalCost / requests).toFixed(4)}` : DASH
  const spark = cost.data?.costTrend?.slice(-SPARK_POINTS).map((p) => p.total_cost)
  return unlessFailed(cost, {
    label: '$ / REQ',
    value,
    tone: value === DASH ? 'muted' : 'ok',
    delta: requests ? `${requests} req` : `${DASH} req`,
    window: FOLLOWS_PERIOD,
    href,
    noData: noRequests(cost),
    spark: spark && spark.length > 1 ? spark : undefined,
  })
}

/**
 * The two spend cards; they open Analytics for a workspace admin (`href`), and are not links for anyone else. $/REQ is
 * the one money figure here (PRD-315 D7), so it opens Analytics on its costs.
 */
export function costCells(cost: CardRead<CostRead>, href: string | null): NumberCell[] {
  // The cost hook answers a failed summary with zeros and says so (`summaryFailed`): that is a failed read.
  const read: CardRead<CostRead> = cost.data?.summaryFailed ? { ...cost, isError: true } : cost
  return [cacheHitCell(read, href), costPerRequestCell(read, href && COSTS_HREF)]
}
