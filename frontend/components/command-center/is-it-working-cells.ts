/**
 * PRD-142 Wave 0 onwards — the cards of the "is it working?" strip (`is-it-working-strip.tsx`), built from its reads.
 * Honest zero and pending states: a card shows "—" rather than fabricate a signal (PRD-185 S12 ACTIVATION, SLOs and
 * DELIVERABLES; PRD-189 S2 COMMERCE; PRD-196 S3 POLICY PLANE; PRD-197 S4 RETRIEVAL).
 *
 * PRD-292:
 * - §4.7: a read that failed (these reads are for workspace admins; anyone else is refused) is a muted dash, never a
 *   0 and never a healthy colour. POLICY PLANE already said "admin only" for a refused read and still does.
 * - §4.8: MISSIONS opens Assignments' Missions, ERRORS opens Activity's failed items, DELIVERABLES opens Deliverables,
 *   POLICY PLANE opens Governance. The others have no page of their own and are not links.
 * - PRD-315 3.1, 3.2: ERRORS counts what Activity lists as failed; MISSIONS reads the server's one Mission count and rate.
 * - §4.9: ERRORS and WIDGET are counts over a window and follow the page's period. SLOs and RETRIEVAL are health checks
 *   over a fixed day ("24h"). ACTIVATION and MISSIONS are totals since the start ("all time"). DELIVERABLES,
 *   PRIMITIVES, COMMERCE and POLICY PLANE are states read now ("now").
 * - PRD-315 4.9: a card whose read answered that nothing has happened or been measured yet is `noData`, and the strip
 *   leaves it out. ERRORS never is: none is an answer.
 */
import type {
  CommerceIntegrityMetric,
  DeliverableFreshnessMetric,
  GovernanceStatus,
  PrimitiveHealthMetric,
  SlosMetric,
  SubstrateHealthMetric,
  WidgetEngagementMetric,
  WorkspaceActivationMetric,
} from '@/lib/api-client'
import type { ErrorsMetric, FailureKind, MissionNumbers } from '@/hooks/use-analytics-api'
import { NUMBER_CARD_HREFS, errorsHref } from '@/lib/command-center/number-links'
import type { CommandCenterPeriod } from '@/lib/command-center/period'
import { policyStage, type PolicyStage } from '@/lib/command-center/policy-plane'

import { ALL_TIME, DASH, FOLLOWS_PERIOD, LAST_DAY, NOW, unlessFailed, type CardRead, type NumberCell } from './number-card'
import type { SparklineTone } from './sparkline'

export interface HealthReads {
  readonly activation: CardRead<WorkspaceActivationMetric>
  readonly mission: CardRead<MissionNumbers>
  readonly errors: CardRead<ErrorsMetric>
  readonly widget: CardRead<WidgetEngagementMetric>
  readonly slos: CardRead<SlosMetric>
  readonly fresh: CardRead<DeliverableFreshnessMetric>
  readonly commerce: CardRead<CommerceIntegrityMetric>
  readonly primitives: CardRead<PrimitiveHealthMetric>
  readonly substrate: CardRead<SubstrateHealthMetric>
  readonly governance: CardRead<GovernanceStatus>
}

type Status = 'green' | 'degraded' | 'down' | 'unknown'
const HOUR_SECONDS = 3600
const HOURS_SHOWN_AS_HOURS = 48
const HOURS_PER_DAY = 24

/** Counts by status, for the primitives and the retrieval seams. */
function statusCounts(items: ReadonlyArray<{ status: Status }>) {
  const count = (status: Status) => items.filter((item) => item.status === status).length
  return {
    total: items.length,
    known: items.length - count('unknown'),
    green: count('green'),
    degraded: count('degraded'),
    down: count('down'),
  }
}

function rollupTone(counts: ReturnType<typeof statusCounts>): SparklineTone {
  if (counts.down > 0) return 'err'
  if (counts.degraded > 0) return 'warn'
  return counts.known > 0 ? 'ok' : 'muted'
}

/** "N unmeasured" when some are not measured yet. */
function unmeasured(counts: ReturnType<typeof statusCounts>): string | null {
  return counts.known < counts.total ? `${counts.total - counts.known} unmeasured` : null
}

function joined(parts: ReadonlyArray<string | null>): string {
  return parts.filter(Boolean).join(' · ')
}

function activationCell(read: HealthReads['activation']): NumberCell {
  const data = read.data
  return unlessFailed(read, {
    label: 'ACTIVATION',
    value: data && data.completed_missions > 0 ? String(data.completed_missions) : DASH,
    tone: data?.activated ? 'ok' : 'muted',
    delta: data?.activated ? 'reached first value' : 'awaiting first value',
    window: ALL_TIME,
    noData: data !== undefined && !data.activated && !(data.completed_missions > 0),
  })
}

function counted(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`
}

function missionsDelta(total: number, finished: number, completed: number): string {
  if (total === 0) return 'no missions yet'
  const all = counted(total, 'mission', 'missions')
  return finished === 0 ? `${all} · none finished yet` : `${completed} of ${finished} completed · ${all}`
}

/** Completed out of the finished ones; the Missions still going are counted, and are not in the rate (PRD-315 3.2). */
function missionsCell(read: HealthReads['mission']): NumberCell {
  const total = read.data?.total_executions ?? 0
  const finished = read.data?.finished_executions ?? total
  return unlessFailed(read, {
    label: 'MISSIONS',
    value: finished > 0 ? `${Math.round(read.data?.value ?? 0)}%` : DASH,
    tone: finished > 0 ? 'ok' : 'muted',
    delta: missionsDelta(total, finished, read.data?.successful_executions ?? 0),
    window: ALL_TIME,
    href: NUMBER_CARD_HREFS.missions,
    noData: read.data !== undefined && total === 0,
  })
}

const FAILURE_WORDS: ReadonlyArray<readonly [FailureKind, string, string]> = [
  ['recipe', 'Playbook run', 'Playbook runs'],
  ['routine', 'routine', 'routines'],
  ['task', 'ticket', 'tickets'],
]

/** What failed, by kind: "2 Playbook runs · 1 ticket". */
function failuresDelta(failures: ErrorsMetric['failures']): string {
  const parts = FAILURE_WORDS.map(([kind, one, many]) => {
    const count = failures?.by_type[kind] ?? 0
    return count > 0 ? counted(count, one, many) : null
  })
  return joined(parts) || 'none'
}

/** The failures Activity lists for the same period: the card opens that list (PRD-315 3.1). */
function errorsCell(read: HealthReads['errors'], period: CommandCenterPeriod): NumberCell {
  const failures = read.data?.failures
  const total = failures?.total ?? 0
  return unlessFailed(read, {
    label: 'ERRORS',
    value: read.data && !failures ? DASH : String(total),
    tone: total > 0 ? 'err' : failures ? 'ok' : 'muted',
    delta: failuresDelta(failures),
    window: FOLLOWS_PERIOD,
    href: errorsHref(period),
  })
}

function sloDelta(slos: SlosMetric['slos'], measured: number): string {
  const breached = slos.find((s) => s.meets_target === false)
  if (measured === 0) return 'awaiting data'
  return breached ? `${breached.sli.replace(/_/g, ' ')} off target` : 'all met'
}

function slosCell(read: HealthReads['slos']): NumberCell {
  const slos = read.data?.slos ?? []
  const measured = slos.filter((s) => s.meets_target !== null).length
  const breached = slos.some((s) => s.meets_target === false)
  const quiet: SparklineTone = measured > 0 ? 'ok' : 'muted'
  return unlessFailed(read, {
    label: 'SLOs',
    value: measured > 0 ? `${slos.filter((s) => s.meets_target === true).length}/${slos.length}` : DASH,
    tone: breached ? 'err' : quiet,
    delta: sloDelta(slos, measured),
    window: LAST_DAY,
    noData: read.data !== undefined && measured === 0,
  })
}

/** How long ago the last Deliverable was produced: "<1h", "5h", "3d", or a dash when never. */
function freshnessLabel(hours: number | null): string {
  if (hours == null) return DASH
  if (hours < 1) return '<1h'
  return hours < HOURS_SHOWN_AS_HOURS ? `${hours}h` : `${Math.floor(hours / HOURS_PER_DAY)}d`
}

function deliverablesCell(read: HealthReads['fresh']): NumberCell {
  const total = read.data?.total ?? 0
  const age = read.data?.age_seconds ?? null
  const hours = age != null ? Math.floor(age / HOUR_SECONDS) : null
  const stale = hours != null && hours >= HOURS_SHOWN_AS_HOURS
  const produced: SparklineTone = stale ? 'warn' : 'ok'
  return unlessFailed(read, {
    label: 'DELIVERABLES',
    value: total > 0 ? freshnessLabel(hours) : DASH,
    tone: total === 0 ? 'muted' : produced,
    delta: total > 0 ? `${total} total · last output` : 'none produced yet',
    window: NOW,
    href: NUMBER_CARD_HREFS.deliverables,
    noData: read.data !== undefined && total === 0,
  })
}

function commerceDelta(data: CommerceIntegrityMetric): string {
  if (data.ok === false) {
    return `cross-sell: ${data.present_fbt_edges} live · last computed ${data.reported_fbt_edges}`
  }
  return data.reported_fbt_edges != null
    ? `cross-sell: ${data.present_fbt_edges} pairs live · in sync`
    : 'no orders sync yet'
}

/** COMMERCE exists only for a workspace with a commerce sync history; any other keeps the strip without it. */
function commerceCell(read: HealthReads['commerce']): NumberCell | null {
  const data = read.data
  if (!data?.synced) return null
  const live: SparklineTone = (data.present_fbt_edges ?? 0) > 0 ? 'ok' : 'muted'
  return {
    label: 'COMMERCE',
    value: data.present_fbt_edges != null ? String(data.present_fbt_edges) : DASH,
    tone: data.ok === false ? 'err' : live,
    delta: commerceDelta(data),
    window: NOW,
  }
}

function widgetCell(read: HealthReads['widget']): NumberCell {
  const sessions = read.data?.sessions ?? 0
  const events = read.data?.by_event_type?.reduce((sum, ev) => sum + ev.count, 0) ?? 0
  return unlessFailed(read, {
    label: 'WIDGET',
    value: String(sessions),
    tone: sessions > 0 ? 'info' : 'muted',
    delta: sessions > 0 ? `${events} events` : DASH,
    window: FOLLOWS_PERIOD,
    noData: read.data !== undefined && sessions === 0,
  })
}

function primitivesCell(read: HealthReads['primitives']): NumberCell {
  const counts = statusCounts(read.data?.primitives ?? [])
  const worst = counts.down > 0 ? `${counts.down} down` : counts.degraded > 0 ? `${counts.degraded} degraded` : 'all green'
  return unlessFailed(read, {
    label: 'PRIMITIVES',
    value: counts.known > 0 ? `${counts.green}/${counts.total}` : DASH,
    tone: rollupTone(counts),
    delta: counts.known === 0 ? 'awaiting checks' : joined([worst, unmeasured(counts)]),
    window: NOW,
    noData: read.data !== undefined && counts.known === 0,
  })
}

function retrievalHeadline(seams: SubstrateHealthMetric['seams'], counts: ReturnType<typeof statusCounts>): string {
  const down = seams.find((s) => s.status === 'down')
  if (down) return `${down.seam} down`
  const degraded = seams.find((s) => s.status === 'degraded')
  if (degraded) return `${degraded.seam} degraded`
  return counts.known === counts.total ? 'all seams green' : `${counts.green} green`
}

/** RETRIEVAL: per-seam substrate health (documents / memory / field); no searches is "awaiting searches", never green. */
function retrievalCell(read: HealthReads['substrate']): NumberCell {
  const seams = read.data?.seams ?? []
  const counts = statusCounts(seams)
  return unlessFailed(read, {
    label: 'RETRIEVAL',
    value: counts.known > 0 ? `${counts.green}/${counts.total}` : DASH,
    tone: rollupTone(counts),
    delta: counts.known === 0 ? 'awaiting searches' : joined([retrievalHeadline(seams, counts), unmeasured(counts)]),
    window: LAST_DAY,
    noData: read.data !== undefined && counts.known === 0,
  })
}

/** What the tile says at each stage of the policy plane. A stage that blocks nothing never reads as ON. */
const POLICY_STAGE: Readonly<Record<PolicyStage, Pick<NumberCell, 'value' | 'tone' | 'delta'>>> = {
  off: { value: 'OFF', tone: 'warn', delta: 'not enforcing yet' },
  shadow: { value: 'WATCHING', tone: 'warn', delta: 'records, blocks nothing' },
  destructive: { value: 'ON', tone: 'ok', delta: 'enforcing for high-risk actions' },
  on: { value: 'ON', tone: 'ok', delta: 'enforcing' },
}

/**
 * POLICY PLANE: is governance enforcing? OFF is shown loudly (the plane ships off) so an operator is never falsely
 * reassured. No answer (not a workspace admin, or loading) is a muted dash.
 */
function policyPlaneCell(read: HealthReads['governance']): NumberCell {
  const stage = policyStage(read.data)
  return {
    label: 'POLICY PLANE',
    ...(stage ? POLICY_STAGE[stage] : { value: DASH, tone: 'muted', delta: 'admin only' }),
    window: NOW,
    href: NUMBER_CARD_HREFS.policyPlane,
  }
}

/** The strip's cards, in order; COMMERCE only where the workspace has synced commerce. */
export function healthCells(reads: HealthReads, period: CommandCenterPeriod): NumberCell[] {
  const commerce = commerceCell(reads.commerce)
  return [
    activationCell(reads.activation),
    missionsCell(reads.mission),
    errorsCell(reads.errors, period),
    slosCell(reads.slos),
    deliverablesCell(reads.fresh),
    ...(commerce ? [commerce] : []),
    widgetCell(reads.widget),
    primitivesCell(reads.primitives),
    retrievalCell(reads.substrate),
    policyPlaneCell(reads.governance),
  ]
}
