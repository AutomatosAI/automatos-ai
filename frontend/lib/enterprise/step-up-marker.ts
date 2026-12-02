'use client'

/**
 * PRD-277 US-406, US-504 — verified step-up return marker stored in tab sessionStorage.
 *
 * Kept in its own leaf module so `session-context.ts` (sign-out) and `step-up.ts`
 * (`useEnterpriseStepUp`) stay acyclic.
 *
 * Before redirecting to OIDC step-up, we record the current person's id (`ownerId`),
 * their current session's `auth_time` (`beforeAuthTime`, in epoch ms), and a 5-minute TTL.
 * On return, `takeStepUpReturned` ALWAYS clears the stored marker and returns `true` ONLY when:
 *   1. the marker is live (not expired and not future-skewed past TTL),
 *   2. the signed-in person (`ownerId`) matches the person who started step-up, and
 *   3. the current session's `auth_time` strictly advanced past `beforeAuthTime`
 *      (so clicking Back/Cancel at the IdP never fires a false "Identity confirmed" toast).
 */

const LOG_PREFIX = '[step-up]'
/** Threshold distinguishing Unix epoch seconds (< 1e12) from epoch milliseconds (>= 1e12). */
const EPOCH_MS_THRESHOLD = 1e12

export const STEP_UP_RETURN_STORAGE_KEY = 'automatos:enterprise:step-up-returned'
/** Ignore pending markers older than 5 minutes so an abandoned redirect never shows a stale toast. */
export const STEP_UP_RETURN_TTL_MS = 5 * 60 * 1000

export type StepUpStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>

export interface StepUpPendingContext {
  readonly ownerId: number | string | null | undefined
  readonly beforeAuthTime: string | number | null | undefined
}

export interface StepUpReturnContext {
  readonly ownerId: number | string | null | undefined
  readonly authTime: string | number | null | undefined
}

interface StoredStepUpMarker {
  readonly ownerId: string
  readonly beforeAuthTime: number
  readonly expiresAt: number
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

export function stepUpTabStorage(): StepUpStorage | null {
  if (typeof window === 'undefined') return null
  try {
    return window.sessionStorage
  } catch (error) {
    console.warn(LOG_PREFIX, 'sessionStorage is not available', error)
    return null
  }
}

function normalizeOwnerId(value: number | string | null | undefined): string | null {
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : null
  if (typeof value === 'string') {
    const trimmed = value.trim()
    return trimmed.length > 0 ? trimmed : null
  }
  return null
}

/** Parse an ISO-8601 string or epoch seconds/milliseconds into epoch ms (>= 0), else null. */
export function parseAuthTimeMs(value: string | number | null | undefined): number | null {
  if (typeof value === 'number') {
    if (!Number.isFinite(value) || value < 0) return null
    return value < EPOCH_MS_THRESHOLD ? value * 1000 : value
  }
  if (typeof value === 'string' && value.trim()) {
    const parsed = Date.parse(value)
    return Number.isFinite(parsed) && parsed >= 0 ? parsed : null
  }
  return null
}

function parseLiveMarker(raw: string, now: number): StoredStepUpMarker | null {
  try {
    const value: unknown = JSON.parse(raw)
    if (!isRecord(value)) return null
    const { ownerId, beforeAuthTime, expiresAt } = value
    if (typeof ownerId !== 'string' || ownerId.length === 0) return null
    if (typeof beforeAuthTime !== 'number' || !Number.isFinite(beforeAuthTime) || beforeAuthTime < 0) return null
    if (typeof expiresAt !== 'number' || !Number.isFinite(expiresAt)) return null
    if (!(now < expiresAt && expiresAt <= now + STEP_UP_RETURN_TTL_MS)) return null
    return { ownerId, beforeAuthTime, expiresAt }
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker was malformed', error)
    return null
  }
}

/** Remove any pending step-up marker (e.g. on sign-out or after a step-up refusal). */
export function clearStepUpPending(storage: StepUpStorage | null = stepUpTabStorage()): void {
  if (storage === null) return
  try {
    storage.removeItem(STEP_UP_RETURN_STORAGE_KEY)
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker could not be cleared', error)
  }
}

/**
 * Record that the browser is leaving for step-up re-authentication, for up to 5 minutes.
 * Fails closed (clears any previous marker and stores nothing) when `ownerId` or
 * `beforeAuthTime` is unavailable so an unverified return can never trigger a false toast.
 */
export function markStepUpPending(
  context: StepUpPendingContext,
  storage: StepUpStorage | null = stepUpTabStorage(),
  now: number = Date.now(),
): void {
  if (storage === null) return
  const ownerId = normalizeOwnerId(context.ownerId)
  const beforeAuthTime = parseAuthTimeMs(context.beforeAuthTime)
  if (ownerId === null || beforeAuthTime === null) {
    clearStepUpPending(storage)
    return
  }
  const marker: StoredStepUpMarker = {
    ownerId,
    beforeAuthTime,
    expiresAt: now + STEP_UP_RETURN_TTL_MS,
  }
  try {
    storage.setItem(STEP_UP_RETURN_STORAGE_KEY, JSON.stringify(marker))
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker could not be stored', error)
  }
}

/**
 * Consume the step-up marker once: ALWAYS clears the stored marker, and returns true ONLY when
 * the marker is live, belongs to the current person (`ownerId`), and `authTime` strictly advanced
 * beyond the pre-step-up `beforeAuthTime`.
 */
export function takeStepUpReturned(
  context: StepUpReturnContext,
  storage: StepUpStorage | null = stepUpTabStorage(),
  now: number = Date.now(),
): boolean {
  if (storage === null) return false
  try {
    const raw = storage.getItem(STEP_UP_RETURN_STORAGE_KEY)
    if (raw === null) return false
    storage.removeItem(STEP_UP_RETURN_STORAGE_KEY)
    const marker = parseLiveMarker(raw, now)
    if (marker === null) return false
    const currentOwnerId = normalizeOwnerId(context.ownerId)
    const currentAuthTime = parseAuthTimeMs(context.authTime)
    if (currentOwnerId === null || currentAuthTime === null) return false
    return marker.ownerId === currentOwnerId && currentAuthTime > marker.beforeAuthTime
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker could not be read', error)
    return false
  }
}
