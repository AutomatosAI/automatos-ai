/**
 * PRD-300 §5.10 (US-209) — a dashboard's history answers, checked where they enter the browser: its versions, one
 * version with its document, and two versions side by side. Null for anything else; an unknown status refuses the
 * whole answer.
 */
import { isBoolean, isNonEmptyString, isRecord, isString, isStringOrNull, parseAll } from '@/lib/described-pages/guards'
import { oneOf, parsePageMessage, parsePageMessageOrNull } from './parse-page'
import type {
  ChangeKind,
  ComparisonSide,
  DashboardComparison,
  PageChangeRow,
  VersionDetail,
  VersionRow,
  VersionStatus,
} from './types'

export const isVersionStatus = oneOf<VersionStatus>(['shown', 'waiting', 'replaced', 'refused', 'withdrawn'])
export const isChangeKind = oneOf<ChangeKind>(['added', 'removed', 'changed'])

function parseVersionRow(value: unknown): VersionRow | null {
  if (!isRecord(value) || !isNonEmptyString(value.version) || !isVersionStatus(value.status)) return null
  if (!isStringOrNull(value.note) || !isString(value.created_at) || !isBoolean(value.by_you)) return null
  if (!isStringOrNull(value.saved_by_name) || !isBoolean(value.can_restore)) return null
  return Object.freeze({
    version: value.version,
    status: value.status,
    note: value.note,
    created_at: value.created_at,
    by_you: value.by_you,
    saved_by_name: value.saved_by_name,
    can_restore: value.can_restore,
  })
}

/** `GET /api/dashboards/{id}/versions`: every version, newest first. */
export function parseVersions(value: unknown): readonly VersionRow[] | null {
  return isRecord(value) ? parseAll(value.versions, parseVersionRow) : null
}

/** `GET /api/dashboards/{id}/versions/{version_id}`: one row of the history and its document. */
export function parseVersionDetail(value: unknown): VersionDetail | null {
  const row = parseVersionRow(value)
  const document = isRecord(value) ? parsePageMessage(value.document) : null
  return row === null || document === null ? null : Object.freeze({ ...row, document })
}

function parseSide(value: unknown): ComparisonSide | null {
  if (!isRecord(value) || !isStringOrNull(value.version) || !isStringOrNull(value.created_at)) return null
  const status = value.status
  if (!(status === null || isVersionStatus(status))) return null
  const document = parsePageMessageOrNull(value.document)
  if (document === undefined) return null
  return Object.freeze({ version: value.version, status, created_at: value.created_at, document })
}

function parseChangeRow(value: unknown): PageChangeRow | null {
  if (!isRecord(value) || !isNonEmptyString(value.component) || !isChangeKind(value.change)) return null
  const props = parseAll(value.props, (item) => (isString(item) ? item : null))
  return props === null ? null : Object.freeze({ component: value.component, change: value.change, props })
}

/** `GET /api/dashboards/{id}/compare`: left, right, and what changed from left to right. */
export function parseComparison(value: unknown): DashboardComparison | null {
  if (!isRecord(value)) return null
  const left = parseSide(value.left)
  const right = parseSide(value.right)
  const changes = parseAll(value.changes, parseChangeRow)
  if (left === null || right === null || changes === null) return null
  return Object.freeze({ left, right, changes })
}
