/**
 * PRD-300 §5.10, §5.13 (US-212) — the rules of Refresh on an open dashboard, pure (the clock is given, in ms):
 *
 * - After a refresh is answered, Refresh cannot be pressed for a minute, the server's own limit (§5.10: "at most once
 *   a minute"). The answer's `next_tick_seconds` is how often the timer runs, not that limit, so it is not used here.
 * - After a refusal (429), it cannot be pressed for the seconds its `Retry-After` gives.
 * - The tiles of a connected app say "Refreshing" from the answer until the figures read after it are newer than the
 *   moment it was asked (`refreshed_at`), or, if they never are (the run failed), for at most two ticks of the timer.
 *   The figures are read again one tick after the answer, a little later than the run.
 */

/** §5.10: a refresh may be asked at most once a minute. */
export const REFRESH_AGAIN_SECONDS = 60
/** How long after a tick the figures are read again: the run itself takes a moment. */
export const READ_AFTER_TICK_SECONDS = 5
/** At most this many ticks of the timer before the tiles stop saying "Refreshing". */
export const REFRESHING_AT_MOST_TICKS = 2
const SECOND_MS = 1000

/** Refresh cannot be pressed until `until`; `done` after an answer, not after a refusal. */
export interface RefreshLock {
  readonly until: number
  readonly done: boolean
}

/** A refresh answered at `at`: the figures are read again at `readAt`; the tiles say "Refreshing" until `until` at most. */
export interface RefreshAsked {
  readonly at: number
  readonly readAt: number
  readonly until: number
}

/** The whole seconds left until `until`, never below 0. */
export function secondsLeft(until: number, now: number): number {
  return Math.max(0, Math.ceil((until - now) / SECOND_MS))
}

export function lockAfterAnswer(now: number): RefreshLock {
  return { until: now + REFRESH_AGAIN_SECONDS * SECOND_MS, done: true }
}

export function lockAfterRefusal(now: number, seconds: number): RefreshLock {
  return { until: now + seconds * SECOND_MS, done: false }
}

export function askedAt(now: number, tickSeconds: number): RefreshAsked {
  return {
    at: now,
    readAt: now + (tickSeconds + READ_AFTER_TICK_SECONDS) * SECOND_MS,
    until: now + (tickSeconds * REFRESHING_AT_MOST_TICKS + READ_AFTER_TICK_SECONDS) * SECOND_MS,
  }
}

/** True while a refresh was answered and no figures newer than it have been read, within its time. */
export function stillRefreshing(asked: RefreshAsked | null, refreshedAt: string | null, now: number): boolean {
  if (asked === null || now >= asked.until) return false
  const fresh = refreshedAt === null ? Number.NaN : Date.parse(refreshedAt)
  return !(Number.isFinite(fresh) && fresh >= asked.at)
}
