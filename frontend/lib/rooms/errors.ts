/**
 * PRD-289 Wave 1 (US-108) — the sentence to show when a room route refuses. The room routes answer a 4xx with their
 * own sentence as `detail` (api/rooms_common.refusal); a body the request model refuses answers FastAPI's list of
 * `{msg}`, whose first message is the sentence (a validator's ValueError, after pydantic's "Value error, " prefix).
 * apiClient's error carries the parsed body (ApiHttpError.body).
 */

const VALUE_ERROR_PREFIX = /^Value error,\s*/
const SIGNED_OUT = 'HTTP 401'
export const SIGNED_OUT_MESSAGE = 'You are signed out. Sign in again and try once more.'

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** The sentence in a `detail`: a string as it is, or the first message of a validation list. */
export function detailSentence(detail: unknown): string | null {
  if (typeof detail === 'string' && detail.trim()) return detail.trim()
  if (!Array.isArray(detail)) return null
  const first = detail.find((item) => isRecord(item) && typeof item.msg === 'string')
  if (!isRecord(first) || typeof first.msg !== 'string') return null
  return first.msg.replace(VALUE_ERROR_PREFIX, '').trim() || null
}

/** The backend's own sentence for a failed room call, else `fallback`. */
export function roomErrorMessage(error: unknown, fallback: string): string {
  const body = isRecord(error) && 'body' in error ? error.body : null
  const fromBody = isRecord(body) ? detailSentence(body.detail) : null
  if (fromBody) return fromBody
  if (error instanceof Error && error.message.startsWith(SIGNED_OUT)) return SIGNED_OUT_MESSAGE
  return fallback
}

const NOT_FOUND = 404

/** True when the room is not there for this person (deleted, or they are no longer in it). */
export function isGone(error: unknown): boolean {
  return isRecord(error) && error.status === NOT_FOUND
}
