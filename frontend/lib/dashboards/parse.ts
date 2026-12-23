/**
 * PRD-300 §5.8 and §5.10 (US-209) — one parser for each answer of the dashboard routes, checked where it enters the
 * browser. Each answers the value in its own shape, or null for anything else: an unknown status or a missing field
 * refuses the whole answer, and the API client turns that null into one plain sentence
 * (lib/described-pages/requests.ts' `readAnswer`). The catalogue, the sources and a trial are in ./parse-sources.ts.
 */
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import {
  type Fields,
  isBoolean,
  isFiniteNumber,
  isNonEmptyString,
  isRecord,
  isString,
  isStringOrNull,
  parseAll,
} from '@/lib/described-pages/guards'
import {
  NO_FEEDS,
  feedStatesOfMessage,
  oneOf,
  parseDataMessage,
  parseFeedStates,
  parsePageMessage,
  parsePageMessageOrNull,
} from './parse-page'
import type {
  Audience,
  DashboardAnswer,
  DashboardChange,
  DashboardData,
  DashboardDraft,
  DashboardListItem,
  DashboardRecord,
  DeletedAnswer,
  DraftAnswer,
  RefreshAnswer,
  Starter,
  StarterApp,
  WaitingVersion,
} from './types'

export { parseDataMessage, parseFeedState, parseFeedStates, parsePageMessage } from './parse-page'
export { parseCatalogue, parseSources, parseTrial, parseWorkspaceAlerts } from './parse-sources'
export { parseComparison, parseVersionDetail, parseVersions } from './parse-history'

const isAudience = oneOf<Audience>(['managers', 'workspace'])
const DRAFT_KEY = 'dashboard_draft'

function isBooleanOrNull(value: unknown): value is boolean | null {
  return value === null || isBoolean(value)
}

/** A dashboard's own record, or null. */
export function parseDashboardRecord(value: unknown): DashboardRecord | null {
  if (!isRecord(value) || !isNonEmptyString(value.id) || !isString(value.title)) return null
  if (!isStringOrNull(value.described_as) || !isAudience(value.audience) || !isBoolean(value.made_by_auto)) return null
  if (!isString(value.created_at) || !isString(value.updated_at)) return null
  if (!isStringOrNull(value.created_by_name) || !isStringOrNull(value.updated_by_name)) return null
  return Object.freeze({
    id: value.id,
    title: value.title,
    described_as: value.described_as,
    audience: value.audience,
    made_by_auto: value.made_by_auto,
    created_at: value.created_at,
    updated_at: value.updated_at,
    created_by_name: value.created_by_name,
    updated_by_name: value.updated_by_name,
  })
}

function parseListItem(value: unknown): DashboardListItem | null {
  const record = parseDashboardRecord(value)
  if (record === null || !isRecord(value)) return null
  if (!isBoolean(value.shown) || !isBooleanOrNull(value.waiting) || !isBoolean(value.can_approve)) return null
  return Object.freeze({ ...record, shown: value.shown, waiting: value.waiting, can_approve: value.can_approve })
}

/** `GET /api/dashboards`: the dashboards the caller may see. */
export function parseDashboardList(value: unknown): readonly DashboardListItem[] | null {
  return isRecord(value) ? parseAll(value.dashboards, parseListItem) : null
}

function parseWaiting(value: unknown): WaitingVersion | null | undefined {
  if (value === null) return null
  if (!isRecord(value) || !isNonEmptyString(value.version) || !isBoolean(value.by_you)) return undefined
  if (!isString(value.created_at) || !isStringOrNull(value.note) || !isStringOrNull(value.saved_by_name)) return undefined
  return Object.freeze({
    version: value.version,
    by_you: value.by_you,
    created_at: value.created_at,
    note: value.note,
    saved_by_name: value.saved_by_name,
  })
}

function flagsRead(value: Fields): boolean {
  return isBoolean(value.can_change) && isBoolean(value.needs_approval) && isBoolean(value.can_approve)
}

/** What every write of a dashboard answers; a document on another catalogue refuses it. */
export function parseDashboardChange(value: unknown): DashboardChange | null {
  if (!isRecord(value) || !flagsRead(value) || value.catalogue !== PAGES_CATALOG_ID) return null
  const dashboard = parseDashboardRecord(value.dashboard)
  const waiting = parseWaiting(value.waiting)
  const document = parsePageMessageOrNull(value.document)
  if (dashboard === null || waiting === undefined || document === undefined) return null
  return Object.freeze({
    dashboard,
    can_change: value.can_change === true,
    needs_approval: value.needs_approval === true,
    can_approve: value.can_approve === true,
    waiting,
    document,
    shown_version: typeof value.shown_version === 'string' && value.shown_version !== '' ? value.shown_version : null,
    catalogue: PAGES_CATALOG_ID,
  })
}

/** `GET /api/dashboards/{id}`: the write's answer, its read's messages (none or one) and the feeds' states. */
export function parseDashboardAnswer(value: unknown): DashboardAnswer | null {
  const change = parseDashboardChange(value)
  if (change === null || !isRecord(value) || !isStringOrNull(value.refreshed_at)) return null
  const messages = parseAll(value.messages, parsePageMessage)
  if (messages === null || messages.length > 1) return null
  const feeds = feedStatesOfMessage(messages[0])
  if (feeds === null) return null
  return Object.freeze({ ...change, messages, refreshed_at: value.refreshed_at, feeds })
}

/** `GET /api/dashboards/{id}/data`: its message (none or one) and the feeds' states it sets. */
export function parseDashboardData(value: unknown): DashboardData | null {
  if (!isRecord(value) || !isStringOrNull(value.refreshed_at)) return null
  const messages = parseAll(value.messages, parseDataMessage)
  if (messages === null || messages.length > 1) return null
  const feeds = messages.length === 0 ? NO_FEEDS : parseFeedStates(messages[0].updateDataModel.value)
  if (feeds === null) return null
  return Object.freeze({ messages, refreshed_at: value.refreshed_at, feeds })
}

/** `POST /api/dashboards/{id}/refresh`. */
export function parseRefresh(value: unknown): RefreshAnswer | null {
  if (!isRecord(value) || !isNonEmptyString(value.dashboard) || !isFiniteNumber(value.next_tick_seconds)) return null
  const feeds = parseAll(value.feeds, (item) => (isString(item) ? item : null))
  if (feeds === null) return null
  return Object.freeze({ dashboard: value.dashboard, feeds, next_tick_seconds: value.next_tick_seconds })
}

/** `DELETE /api/dashboards/{id}`. */
export function parseDeleted(value: unknown): DeletedAnswer | null {
  if (!isRecord(value) || !isNonEmptyString(value.deleted) || !isFiniteNumber(value.versions)) return null
  return Object.freeze({ deleted: value.deleted, versions: value.versions })
}

function parseStarterApp(value: unknown): StarterApp | null {
  if (!isRecord(value) || !isNonEmptyString(value.app) || !isString(value.label) || !isBoolean(value.connected)) {
    return null
  }
  return Object.freeze({ app: value.app, label: value.label, connected: value.connected })
}

function parseStarter(value: unknown): Starter | null {
  if (!isRecord(value) || !isNonEmptyString(value.key) || !isString(value.title)) return null
  if (!isString(value.described_as) || !isBoolean(value.ready)) return null
  const apps = parseAll(value.apps, parseStarterApp)
  const document = parsePageMessageOrNull(value.document)
  if (apps === null || document === undefined) return null
  return Object.freeze({
    key: value.key,
    title: value.title,
    described_as: value.described_as,
    apps,
    ready: value.ready,
    document,
  })
}

/** `GET /api/dashboards/starters`. */
export function parseStarters(value: unknown): readonly Starter[] | null {
  return isRecord(value) ? parseAll(value.starters, parseStarter) : null
}

/** `POST /api/dashboards/draft`: the checked document, its read (one message) and the feeds' states. */
export function parseDraftAnswer(value: unknown): DraftAnswer | null {
  if (!isRecord(value)) return null
  const document = parsePageMessage(value.document)
  const messages = parseAll(value.messages, parsePageMessage)
  if (document === null || messages === null || messages.length !== 1) return null
  const feeds = feedStatesOfMessage(messages[0])
  return feeds === null ? null : Object.freeze({ document, messages, feeds })
}

/**
 * The draft Auto hands over: the `dashboard_draft` of a chat turn's `tool-data` frame (§5.13), with the version it was
 * drafted from when the server names one. Null when the frame carries none or it is malformed.
 */
export function parseDashboardDraft(frame: unknown): DashboardDraft | null {
  const value = isRecord(frame) ? frame[DRAFT_KEY] : undefined
  if (!isRecord(value) || !isString(value.title) || !isStringOrNull(value.described_as)) return null
  const dashboardId = value.dashboard_id ?? null
  if (!isStringOrNull(dashboardId)) return null
  const document = parsePageMessage(value.document)
  if (document === null) return null
  const base = isString(value.base_version) && value.base_version !== '' ? { base_version: value.base_version } : {}
  return Object.freeze({ title: value.title, described_as: value.described_as, document, dashboard_id: dashboardId, ...base })
}
