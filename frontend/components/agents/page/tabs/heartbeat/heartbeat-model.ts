/**
 * PRD-291 §4.3 — the Heartbeat tab's shapes and pure helpers: the config as the route answers it, the
 * editable fields and what counts as a change. Save sends the draft as it is: every field the route reads.
 */
import { RUN_ERRORED, RUN_SKIPPED, SKIP_REASONS, SKIPPED_STATUS, SUCCESS_STATUS } from './heartbeat-copy'

export interface HeartbeatConfig {
  readonly enabled: boolean
  readonly interval_minutes: number
  readonly inherit_active_hours: boolean
  readonly active_hours_start: string
  readonly active_hours_end: string
  readonly prompt: string
  readonly auto_act: boolean
  readonly report_to: string
  readonly webhook_url: string
}

export type HeartbeatField = keyof HeartbeatConfig

export interface HeartbeatResult {
  readonly status?: string
  readonly created_at?: string | null
  /** What each check found: `{ check, detail }` rows, or the stored text when it could not be read as rows. */
  readonly findings?: unknown
}

export const DEFAULT_HEARTBEAT: HeartbeatConfig = {
  enabled: false,
  interval_minutes: 60,
  inherit_active_hours: true,
  active_hours_start: '08:00',
  active_hours_end: '20:00',
  prompt: '',
  auto_act: false,
  report_to: 'orchestrator',
  webhook_url: '',
}

export const HEARTBEAT_FIELDS: readonly HeartbeatField[] = [
  'enabled', 'interval_minutes', 'inherit_active_hours', 'active_hours_start', 'active_hours_end',
  'prompt', 'auto_act', 'report_to', 'webhook_url',
]

/**
 * The interval `PUT /api/heartbeat/agents/{id}/config` accepts: `HeartbeatConfigPayload.interval_minutes`
 * in `orchestrator/api/heartbeat.py` is `Field(60, ge=5, le=1440)`. An option outside it is refused (422).
 */
export const MIN_INTERVAL_MINUTES = 5
export const MAX_INTERVAL_MINUTES = 1440

export interface IntervalOption {
  readonly minutes: number
  readonly label: string
}

const OFFERED_INTERVALS: readonly IntervalOption[] = [
  { minutes: 15, label: 'Every 15 minutes' },
  { minutes: 30, label: 'Every 30 minutes' },
  { minutes: 60, label: 'Every hour' },
  { minutes: 120, label: 'Every 2 hours' },
  { minutes: 240, label: 'Every 4 hours' },
  { minutes: 480, label: 'Every 8 hours' },
  { minutes: 1440, label: 'Daily' },
]

/** The choices offered, each one the route accepts. */
export const INTERVAL_OPTIONS: readonly IntervalOption[] = OFFERED_INTERVALS.filter(
  (option) => option.minutes >= MIN_INTERVAL_MINUTES && option.minutes <= MAX_INTERVAL_MINUTES,
)

/** A stored interval that is not one of the choices, in the list's own wording. */
export function intervalLabel(minutes: number): string {
  return `Every ${minutes} minutes`
}

/**
 * The choices for a stored interval: the offered ones, plus the stored one in its place when it is not
 * among them, so the field always shows what is stored and opening it changes nothing.
 */
export function intervalOptionsFor(stored: number): readonly IntervalOption[] {
  if (INTERVAL_OPTIONS.some((option) => option.minutes === stored)) return INTERVAL_OPTIONS
  return [...INTERVAL_OPTIONS, { minutes: stored, label: intervalLabel(stored) }].sort((a, b) => a.minutes - b.minutes)
}

/** What the popup's default was; sent when the person picks the workspace's notifications. */
export const REPORT_TO_WORKSPACE = 'orchestrator'
export const REPORT_TO_AUTO = 'auto'
export const REPORT_TO_WEBHOOK = 'webhook'

export type ReportChoice = typeof REPORT_TO_WORKSPACE | typeof REPORT_TO_AUTO | typeof REPORT_TO_WEBHOOK

type Json = Readonly<Record<string, unknown>>

function isRecord(value: unknown): value is Json {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function textOr(value: unknown, fallback: string): string {
  return typeof value === 'string' ? value : fallback
}

/** The config read laid over the defaults, field by field; a field of the wrong type keeps its default. */
export function heartbeatConfigOf(read: unknown): HeartbeatConfig {
  if (!isRecord(read)) return DEFAULT_HEARTBEAT
  const base = DEFAULT_HEARTBEAT
  return {
    enabled: typeof read.enabled === 'boolean' ? read.enabled : base.enabled,
    interval_minutes: typeof read.interval_minutes === 'number' ? read.interval_minutes : base.interval_minutes,
    inherit_active_hours: typeof read.inherit_active_hours === 'boolean' ? read.inherit_active_hours : base.inherit_active_hours,
    active_hours_start: textOr(read.active_hours_start, base.active_hours_start),
    active_hours_end: textOr(read.active_hours_end, base.active_hours_end),
    prompt: textOr(read.prompt, base.prompt),
    auto_act: typeof read.auto_act === 'boolean' ? read.auto_act : base.auto_act,
    report_to: textOr(read.report_to, base.report_to),
    webhook_url: textOr(read.webhook_url, base.webhook_url),
  }
}

/** True when the two configs agree on every drawn field. */
export function sameHeartbeat(a: HeartbeatConfig, b: HeartbeatConfig): boolean {
  return HEARTBEAT_FIELDS.every((field) => a[field] === b[field])
}

/** A new config with one field changed. */
export function withHeartbeatField<K extends HeartbeatField>(
  config: HeartbeatConfig, key: K, value: HeartbeatConfig[K],
): HeartbeatConfig {
  return { ...config, [key]: value }
}

/**
 * Which of the three routes a stored `report_to` takes. The backend routes only `auto` and `webhook`;
 * every other value (slack, telegram, orchestrator, empty, an old one) goes to the workspace's own
 * notification channels, so it reads as that choice and is sent back as stored until another is picked.
 */
export function reportChoiceOf(reportTo: string): ReportChoice {
  if (reportTo === REPORT_TO_AUTO || reportTo === REPORT_TO_WEBHOOK) return reportTo
  return REPORT_TO_WORKSPACE
}

/** The last result as the route answered it, or null when there is none. */
export function heartbeatResultOf(read: unknown): HeartbeatResult | null {
  return isRecord(read) ? (read as HeartbeatResult) : null
}

function findingText(finding: unknown): string {
  return textOr(isRecord(finding) ? finding.detail : finding, '').trim()
}

/** What a run found, as text: one paragraph per finding, empty when none of them says anything. */
export function findingsText(findings: unknown): string {
  const rows = Array.isArray(findings) ? findings : [findings]
  return rows.map(findingText).filter(Boolean).join('\n\n')
}

/**
 * What to tell the person about a run that did not go well, from the run route's answer; null when it ran and
 * worked. The route answers 200 for a run it skipped (with the reason) and for one that ended in an error, and
 * an empty answer when the agent may not run at all.
 */
export function runProblemOf(answer: unknown): string | null {
  if (!isRecord(answer)) return RUN_SKIPPED
  if (answer.status === SUCCESS_STATUS) return null
  if (answer.status !== SKIPPED_STATUS) return RUN_ERRORED
  const why = textOr(answer.detail, '') || SKIP_REASONS[textOr(answer.reason, '')] || findingsText(answer.findings)
  return why ? `${RUN_SKIPPED} ${why}` : RUN_SKIPPED
}
