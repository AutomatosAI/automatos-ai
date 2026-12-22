/**
 * PRD-300 §5.10 and §5.13 (US-209) — what the dashboard hooks read from a refusal and from a read: the status of a
 * refused request, the seconds a refused refresh says to wait (`Retry-After`), whether the same request would be
 * refused again, and the figures a read already carries (so the timer on `/data` starts from them). Pure.
 */
import { FEEDS_ROOT } from '@/lib/a2ui/limits'
import { isRecord } from '@/lib/described-pages/guards'
import {
  UNREADABLE_ALERTS,
  UNREADABLE_CATALOGUE,
  UNREADABLE_COMPARISON,
  UNREADABLE_DASHBOARD,
  UNREADABLE_DELETED,
  UNREADABLE_DRAFT,
  UNREADABLE_FIGURES,
  UNREADABLE_HISTORY,
  UNREADABLE_LIST,
  UNREADABLE_REFRESH,
  UNREADABLE_SOURCES,
  UNREADABLE_STARTERS,
  UNREADABLE_TRIAL,
  UNREADABLE_VERSION,
} from './labels'
import type { DashboardAnswer, DashboardData } from './types'

export const TOO_MANY_REQUESTS = 429
const RETRY_AFTER_HEADER = 'Retry-After'
const CLIENT_ERROR_FLOOR = 400
const SERVER_ERROR_FLOOR = 500
const FEEDS_PATH = `/${FEEDS_ROOT}`
/** The sentences an answer the browser could not read is thrown as (the API client's `readAnswer`). */
const UNREADABLE: ReadonlySet<string> = new Set([
  UNREADABLE_ALERTS, UNREADABLE_CATALOGUE, UNREADABLE_COMPARISON, UNREADABLE_DASHBOARD, UNREADABLE_DELETED, UNREADABLE_DRAFT,
  UNREADABLE_FIGURES, UNREADABLE_HISTORY, UNREADABLE_LIST, UNREADABLE_REFRESH, UNREADABLE_SOURCES,
  UNREADABLE_STARTERS, UNREADABLE_TRIAL, UNREADABLE_VERSION,
])

/** The HTTP status a refused request carries, or null. */
export function statusOf(error: unknown): number | null {
  return isRecord(error) && typeof error.status === 'number' ? error.status : null
}

/** The whole seconds a 429 says to wait (`Retry-After`), or null when it is no 429 or says nothing readable. */
export function retryAfterSeconds(error: unknown): number | null {
  if (statusOf(error) !== TOO_MANY_REQUESTS || !isRecord(error)) return null
  const raw = error.headers instanceof Headers ? error.headers.get(RETRY_AFTER_HEADER) : null
  const seconds = raw === null ? Number.NaN : Number(raw)
  return Number.isFinite(seconds) && seconds >= 0 ? Math.ceil(seconds) : null
}

/** True for an answer the browser could not read: a plain Error with one of the sentences above and no status. */
export function isUnreadableAnswer(error: unknown): boolean {
  return error instanceof Error && UNREADABLE.has(error.message) && statusOf(error) === null
}

/** True for a refusal the same request will meet again: a 4xx, or an answer the browser cannot read. */
export function isLastingRefusal(error: unknown): boolean {
  if (isUnreadableAnswer(error)) return true
  const status = statusOf(error)
  return status !== null && status >= CLIENT_ERROR_FLOOR && status < SERVER_ERROR_FLOOR
}

/** The figures a read carries, as `/data` answers them; undefined while no version is shown. */
export function dataOfAnswer(answer: DashboardAnswer): DashboardData | undefined {
  const message = answer.messages[0]
  if (message === undefined) return undefined
  const value = message.createSurface.dataModel?.[FEEDS_ROOT]
  if (!isRecord(value)) return undefined
  return {
    messages: [{ version: '1.0', updateDataModel: { surfaceId: message.createSurface.surfaceId, path: FEEDS_PATH, value } }],
    refreshed_at: answer.refreshed_at,
    feeds: answer.feeds,
  }
}
