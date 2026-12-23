'use client'

/**
 * PRD-277 US-406, US-504 — step-up in enterprise: the person confirms it's them by signing in
 * again at the organisation's identity provider.
 *
 * The API refuses a sensitive action from a sign-in older than its window with
 *   403 {code: "step_up_required", detail, step_up: {start: "/api/v1/auth/oidc/start?step_up=1", max_age_minutes}}
 * (orchestrator/core/auth/step_up.py `sign_in_again_body`). Then the browser goes to that start
 * address, with the page it is on as `return_to`; the API's rule decides whether that path may be
 * used. The chat box's unsent text is kept first (kept-chat-draft.ts). Nothing about the action is
 * kept: on return the person does it again, now with a fresh sign-in.
 *
 * Only the API's own start route is followed: a `start` naming anything else is not a step-up the
 * web app knows, and the refusal is thrown as it came.
 */
import { useCallback, useEffect, useRef } from 'react'

import { SIGN_IN_START_PATH, currentPath, signInStartUrl, type WhoAmI } from './auth-api'
import { keepChatDraft } from './kept-chat-draft'
import { STEP_UP_REQUIRED_CODE } from './messages'
import { useEnterpriseSession } from './session-context'
import {
  clearStepUpPending,
  markStepUpPending,
  parseAuthTimeMs,
  stepUpTabStorage,
  type StepUpPendingContext,
  type StepUpStorage,
} from './step-up-marker'

export {
  STEP_UP_RETURN_STORAGE_KEY,
  STEP_UP_RETURN_TTL_MS,
  clearStepUpPending,
  markStepUpPending,
  parseAuthTimeMs,
  takeStepUpReturned,
  type StepUpPendingContext,
  type StepUpReturnContext,
  type StepUpStorage,
} from './step-up-marker'

const FORBIDDEN_STATUS = 403

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

/** The API's start address in a `step_up_required` refusal, when it is the API's own start route; else null. */
export function signInAgainStartOf(error: unknown): string | null {
  if (!isRecord(error) || error.status !== FORBIDDEN_STATUS || !isRecord(error.body)) return null
  const body = error.body
  if (body.code !== STEP_UP_REQUIRED_CODE || !isRecord(body.step_up)) return null
  const start = body.step_up.start
  if (typeof start !== 'string') return null
  const path = start.split('?')[0]
  return path === SIGN_IN_START_PATH ? start : null
}

/** Where the browser goes: a seam so tests can watch it. */
export type Navigate = (url: string) => void

const assignLocation: Navigate = (url) => window.location.assign(url)

/** Keep the chat draft, record the pre-step-up marker when known, and send the browser to sign in again; the returned promise never settles. */
export function signInAgainFor<Result>(
  start: string,
  navigate: Navigate = assignLocation,
  storage: StepUpStorage | null = stepUpTabStorage(),
  now: number = Date.now(),
  context?: StepUpPendingContext,
): Promise<Result> {
  keepChatDraft()
  if (context) markStepUpPending(context, storage, now)
  else clearStepUpPending(storage)
  navigate(signInStartUrl(currentPath(), start))
  return new Promise<Result>(() => {})
}

export const ENTERPRISE_STEP_UP_START = `${SIGN_IN_START_PATH}?step_up=1`
export const STEP_UP_FORM_GUARD_KEY = 'automatos:enterprise:step-up-form-guard'
const STEP_UP_FORM_GUARD_TTL_MS = 60_000
const MS_PER_MINUTE = 60_000

interface StepUpFormGuard {
  readonly path: string
  readonly authTime: string | number | null
  readonly attemptedAt: number
}

function readFormGuard(storage: StepUpStorage | null): StepUpFormGuard | null {
  if (!storage) return null
  try {
    const raw = storage.getItem(STEP_UP_FORM_GUARD_KEY)
    if (!raw) return null
    const parsed = JSON.parse(raw) as Partial<StepUpFormGuard>
    if (typeof parsed.path !== 'string' || typeof parsed.attemptedAt !== 'number') return null
    return { path: parsed.path, authTime: parsed.authTime ?? null, attemptedAt: parsed.attemptedAt }
  } catch {
    return null
  }
}

export function clearStepUpFormGuard(storage: StepUpStorage | null = stepUpTabStorage()): void {
  try { storage?.removeItem(STEP_UP_FORM_GUARD_KEY) } catch { /* ignore storage errors */ }
}

function shouldSkipPreOpenRedirect(
  path: string,
  authTime: string | number | null,
  storage: StepUpStorage | null,
  now: number,
): boolean {
  const prev = readFormGuard(storage)
  if (!prev || prev.path !== path) return false
  // Same auth_time (user hit Back/Cancel or IdP returned unchanged/null auth_time) OR within
  // the short cooldown (breaks infinite loops under client/server clock skew).
  return prev.authTime === authTime || now - prev.attemptedAt < STEP_UP_FORM_GUARD_TTL_MS
}

/**
 * PRD-318 US-204.3 — Whether the current enterprise session's step-up window has elapsed, using
 * `step_up_expires_at` or `step_up_max_age_minutes` from `GET /api/v1/auth/me` (never hardcoded).
 */
export function isEnterpriseStepUpStale(who: WhoAmI | null | undefined, now: number = Date.now()): boolean {
  if (!who || who.edition !== 'enterprise' || !who.session) return false
  const expiresAt = parseAuthTimeMs(who.session.step_up_expires_at)
  if (expiresAt !== null) return now >= expiresAt
  const maxAge = who.session.step_up_max_age_minutes
  if (typeof maxAge !== 'number' || !Number.isFinite(maxAge) || maxAge <= 0) return false
  const authTimeMs = parseAuthTimeMs(who.session.auth_time)
  return authTimeMs === null || now >= authTimeMs + maxAge * MS_PER_MINUTE
}

/**
 * PRD-318 US-204.3 — Redirect to enterprise re-authentication when a step-up-protected form opens
 * with an expired window, before the person types anything that would be lost on redirect.
 * Persists a per-tab guard in sessionStorage so Back/Cancel, null auth_time, or clock skew never loop.
 */
export function useEnsureEnterpriseStepUp(active: boolean, navigate: Navigate = assignLocation): void {
  const session = useEnterpriseSession()
  const who = session?.who ?? null
  const redirected = useRef(false)
  useEffect(() => {
    if (!active) { redirected.current = false; return }
    if (redirected.current || !isEnterpriseStepUpStale(who)) return
    const storage = stepUpTabStorage()
    const path = currentPath()
    const authTime = who?.session?.auth_time ?? null
    const now = Date.now()
    if (shouldSkipPreOpenRedirect(path, authTime, storage, now)) return
    redirected.current = true
    try {
      storage?.setItem(STEP_UP_FORM_GUARD_KEY, JSON.stringify({ path, authTime, attemptedAt: now }))
    } catch { /* ignore storage errors */ }
    void signInAgainFor(ENTERPRISE_STEP_UP_START, navigate, storage, now, {
      ownerId: who?.person.id,
      beforeAuthTime: who?.session?.auth_time,
    })
  }, [active, who, navigate])
}

/**
 * `useStepUp`'s enterprise implementation (lib/theme-host/api.ts): the action as it is, except
 * that a step-up refusal sends the browser to sign in again.
 */
export function useEnterpriseStepUp<Args extends unknown[], Result>(
  action: (...args: Args) => Promise<Result>,
  _options?: unknown,
): (...args: Args) => Promise<Result> {
  const session = useEnterpriseSession()
  const who = session?.who ?? null
  return useCallback(
    async (...args: Args) => {
      try {
        return await action(...args)
      } catch (error) {
        const start = signInAgainStartOf(error)
        if (start === null) throw error
        return signInAgainFor<Result>(start, assignLocation, stepUpTabStorage(), Date.now(), {
          ownerId: who?.person.id,
          beforeAuthTime: who?.session?.auth_time,
        })
      }
    },
    [action, who],
  )
}
