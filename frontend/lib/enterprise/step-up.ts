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
import { useCallback } from 'react'

import { SIGN_IN_START_PATH, currentPath, signInStartUrl } from './auth-api'
import { keepChatDraft } from './kept-chat-draft'
import { STEP_UP_REQUIRED_CODE } from './messages'

const FORBIDDEN_STATUS = 403
const LOG_PREFIX = '[step-up]'

export const STEP_UP_RETURN_STORAGE_KEY = 'automatos:enterprise:step-up-returned'
/** Ignore pending markers older than 5 minutes so an abandoned redirect never shows a stale toast. */
export const STEP_UP_RETURN_TTL_MS = 5 * 60 * 1000

export type StepUpStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

function tabStorage(): StepUpStorage | null {
  if (typeof window === 'undefined') return null
  try {
    return window.sessionStorage
  } catch (error) {
    console.warn(LOG_PREFIX, 'sessionStorage is not available', error)
    return null
  }
}

function isLiveMarker(raw: string, now: number): boolean {
  try {
    const value: unknown = JSON.parse(raw)
    if (!isRecord(value) || typeof value.expiresAt !== 'number' || !Number.isFinite(value.expiresAt)) return false
    return now < value.expiresAt && value.expiresAt <= now + STEP_UP_RETURN_TTL_MS
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker was malformed', error)
    return false
  }
}

/** Record that the browser is leaving for step-up re-authentication, for up to 5 minutes. */
export function markStepUpPending(storage: StepUpStorage | null = tabStorage(), now: number = Date.now()): void {
  if (storage === null) return
  try {
    storage.setItem(STEP_UP_RETURN_STORAGE_KEY, JSON.stringify({ expiresAt: now + STEP_UP_RETURN_TTL_MS }))
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker could not be stored', error)
  }
}

/** Remove any pending step-up marker (e.g. on sign-out or after a step-up refusal). */
export function clearStepUpPending(storage: StepUpStorage | null = tabStorage()): void {
  if (storage === null) return
  try {
    storage.removeItem(STEP_UP_RETURN_STORAGE_KEY)
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker could not be cleared', error)
  }
}

/**
 * Consume the step-up marker once: returns true if the tab left for step-up within the last 5
 * minutes, and clears the marker immediately either way so the toast can never fire twice.
 */
export function takeStepUpReturned(storage: StepUpStorage | null = tabStorage(), now: number = Date.now()): boolean {
  if (storage === null) return false
  try {
    const raw = storage.getItem(STEP_UP_RETURN_STORAGE_KEY)
    if (raw === null) return false
    storage.removeItem(STEP_UP_RETURN_STORAGE_KEY)
    return isLiveMarker(raw, now)
  } catch (error) {
    console.warn(LOG_PREFIX, 'the step-up marker could not be read', error)
    return false
  }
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

/** Keep the chat draft, mark the tab as stepping up, and send the browser to sign in again; the returned promise never settles. */
export function signInAgainFor<Result>(
  start: string,
  navigate: Navigate = assignLocation,
  storage: StepUpStorage | null = tabStorage(),
  now: number = Date.now(),
): Promise<Result> {
  keepChatDraft()
  markStepUpPending(storage, now)
  navigate(signInStartUrl(currentPath(), start))
  return new Promise<Result>(() => {})
}

/**
 * `useStepUp`'s enterprise implementation (lib/theme-host/api.ts): the action as it is, except
 * that a step-up refusal sends the browser to sign in again.
 */
export function useEnterpriseStepUp<Args extends unknown[], Result>(
  action: (...args: Args) => Promise<Result>,
  _options?: unknown,
): (...args: Args) => Promise<Result> {
  return useCallback(
    async (...args: Args) => {
      try {
        return await action(...args)
      } catch (error) {
        const start = signInAgainStartOf(error)
        if (start === null) throw error
        return signInAgainFor<Result>(start)
      }
    },
    [action],
  )
}
