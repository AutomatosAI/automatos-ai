/** PRD-292 §4.7, PRD-313 US-301 — an audit row in words: who acted, on what, and what changed. */
import type { AuditLogRow } from '@/lib/api-client'

export const ACTION_PREFIXES = [
  { value: '', label: 'All actions' },
  { value: 'agent:', label: 'Agents' },
  { value: 'playbook:', label: 'Playbooks' },
  { value: 'document:', label: 'Documents' },
  { value: 'credential', label: 'Credentials' },
  { value: 'api_key:', label: 'API keys' },
  { value: 'tool:', label: 'What agents did' },
  { value: 'policy:', label: 'Policy verdicts' },
  { value: 'gdpr:', label: 'GDPR' },
  { value: 'approval_grant:', label: 'Approvals' },
  { value: 'governance:', label: 'Governance config' },
  { value: 'audit:', label: 'The audit log itself' },
  { value: 'content_reported', label: 'Content reports' },
] as const

export const ACTOR_TYPES = [
  { value: '', label: 'Any actor' },
  { value: 'user', label: 'User' },
  { value: 'agent', label: 'Agent' },
  { value: 'api_key', label: 'API key' },
  { value: 'system', label: 'System' },
] as const

/** Who did it, once their right to erasure emptied it. */
export const ERASED = 'Erased'

/** Somebody who is not one of the workspace's people, such as the operator of the install. The server names no more. */
export const OUTSIDER = 'Not a member'

export function when(iso: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  return Number.isNaN(d.getTime())
    ? '—'
    : d.toLocaleString('en-GB', { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
}

/** The kind of actor: "User", not "user". */
export function actorWord(actorType: string): string {
  return ACTOR_TYPES.find((o) => o.value === actorType)?.label ?? actorType
}

/** The kinds that people know by another name than the log's (PRD-315 8.4). */
const KIND_NAMES: Readonly<Record<string, string>> = { task: 'ticket', board_task: 'ticket' }

function kindName(resourceType: string): string {
  return KIND_NAMES[resourceType] ?? resourceType.replace(/_/g, ' ')
}

/** A kind of thing in words: "Ticket", never "board_task". */
export function kindWords(resourceType: string | null): string {
  const kind = kindName(resourceType ?? '')
  return kind ? kind.charAt(0).toUpperCase() + kind.slice(1) : ''
}

/** What was acted on, never "board_task:42": its name, else its kind in words and its id. */
export function resourceWords(row: Pick<AuditLogRow, 'resource_name' | 'resource_type' | 'resource_id'>): string {
  if (row.resource_name) return row.resource_name
  return [kindWords(row.resource_type), row.resource_id ?? ''].filter(Boolean).join(' ')
}

function fieldList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((each): each is string => typeof each === 'string') : []
}

/** Somebody read the log (services/audit_state.py). */
const READ = 'audit:read'

/** What they looked for in it: one thing's history, or the filters they used. */
function lookedFor(filters: unknown): string {
  const { thing, ...others } = (filters ?? {}) as Record<string, unknown>
  const { type, id } = (thing ?? {}) as Record<string, unknown>
  const what = [type && kindName(String(type)), id].filter(Boolean).join(' ')
  const names = Object.keys(others).map((name) => name.replace(/_/g, ' '))
  return [what && `History of ${what}`, names.length > 0 && `Filtered by ${names.join(', ')}`]
    .filter(Boolean).join('. ')
}

/** Why, or which fields changed. */
export function detailSummary(row: AuditLogRow): string {
  if (row.content_erased) return ERASED
  const d = row.details || {}
  const said = d.reason ?? d.verdict ?? d.scope ?? d.status
  if (said !== undefined && said !== null) return String(said)
  if (row.action === READ) return d.feed ? 'The feed, every entry' : lookedFor(d.filters)
  const changed = fieldList(d.changed)
  return changed.length > 0 ? `Changed ${changed.map((name) => name.replace(/_/g, ' ')).join(', ')}` : ''
}

/** The first or the last moment of a day picked in a date field, in the reader's own time zone. */
export function dayEdge(day: string, edge: 'start' | 'end'): string | undefined {
  if (!day) return undefined
  const moment = new Date(`${day}T${edge === 'start' ? '00:00:00.000' : '23:59:59.999'}`)
  return Number.isNaN(moment.getTime()) ? undefined : moment.toISOString()
}

/** The day after one picked in a date field, as the field says it. */
export function nextDay(day: string): string {
  const next = new Date(`${day}T12:00:00Z`)
  if (Number.isNaN(next.getTime())) return ''
  next.setUTCDate(next.getUTCDate() + 1)
  return next.toISOString().slice(0, 10)
}

/** The server stops counting a long log after this many rows. */
const MAX_COUNTED = 10_000

/** Whether there is a page after this one, when the log was not counted to its end. */
export function hasMore(offset: number, shown: number, size: number, total: number): boolean {
  return total > MAX_COUNTED ? shown === size : offset + size < total
}

/** Under one thing's history: the rows that an erasure left without the thing they were about. */
export function erasedBesideLine(count: number, kind: string): string {
  const rows = count === 1 ? '1 entry' : `${totalWords(count)} entries`
  return `${rows} about this kind of thing (${kind}) no longer say which one: an erasure emptied what they said.`
}

export function totalWords(total: number): string {
  return total > MAX_COUNTED ? `${MAX_COUNTED.toLocaleString('en-GB')}+` : String(total)
}
