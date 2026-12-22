import { writeCookie } from '@/lib/cookies'
import { lookScope, SCOPE_SEPARATOR } from '@/lib/look-kit/scope'
import { UI_STYLE_COOKIE_MAX_AGE_S } from '@/lib/ui-style'

import type { StudioLook } from './contract'
import { parseStoredStudioLook, storedStudioLook } from './parse'

/**
 * PRD-301 §4.4, D18 (US-204) — the cookie copy of the last resolved Studio look, for the first paint
 * when the server's fetch misses its 300 ms. Written by the one cookie writer (lib/cookies.ts) with
 * the style cookie's lifetime, after the painter has painted the browser's own answer.
 *
 * It holds the look without its tokens: both tones' tokens would not fit STUDIO_LOOK_COOKIE_MAX_BYTES
 * once URL-encoded, and they are a pure function of the ten colours (tokens.ts deriveStudioTokens), so
 * the root layout derives them again when it reads the copy. Each copy names its scope, the workspace
 * and the user (look-kit scope.ts lookScope), and the layout paints it only for that same user: never
 * a wrong person's look. A copy over the cap is not written (an old one is deleted instead).
 */

export const STUDIO_LOOK_COOKIE = 'automatos-studio-look'
/** The most the cookie's value may be, encoded. */
export const STUDIO_LOOK_COOKIE_MAX_BYTES = 3072
/** The copy's format; a copy of another one is no copy. */
const COOKIE_VERSION = 1
/** Max-Age that deletes a cookie. */
const COOKIE_EXPIRED_S = 0
/** A workspace id the layout may name to the backend: a UUID or another plain id. */
const WORKSPACE_ID = /^[A-Za-z0-9-]{1,64}$/

/** What the layout reads back: the scope's two parts and the look. */
export interface StoredStudioLook {
  readonly workspaceId: string
  readonly user: string
  readonly look: StudioLook
}

/** The cookie's value for `look` in this scope; null when it would be over STUDIO_LOOK_COOKIE_MAX_BYTES. */
export function studioLookCookieValue(workspaceId: string, userId: string | null | undefined, look: StudioLook): string | null {
  const body = { v: COOKIE_VERSION, s: lookScope(workspaceId, userId), l: storedStudioLook(look) }
  const value = encodeURIComponent(JSON.stringify(body))
  return value.length > STUDIO_LOOK_COOKIE_MAX_BYTES ? null : value
}

function decoded(value: string): unknown {
  try {
    return JSON.parse(decodeURIComponent(value))
  } catch (error) {
    console.error('[studio-look] the cookie copy is unreadable; nothing is painted from it', error)
    return null
  }
}

function scopeParts(scope: unknown): readonly [string, string] | null {
  if (typeof scope !== 'string') return null
  const at = scope.indexOf(SCOPE_SEPARATOR)
  if (at < 0) return null
  const workspaceId = scope.slice(0, at)
  const user = scope.slice(at + 1)
  return WORKSPACE_ID.test(workspaceId) && user.length > 0 ? [workspaceId, user] : null
}

/** The cookie's copy, checked: its scope's parts and the look with its tokens derived again; null for anything else. */
export function parseStudioLookCookie(value: string | null | undefined): StoredStudioLook | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > STUDIO_LOOK_COOKIE_MAX_BYTES) return null
  const body = decoded(value)
  if (typeof body !== 'object' || body === null || Array.isArray(body)) return null
  const record = body as Readonly<Record<string, unknown>>
  const parts = scopeParts(record.s)
  const look = record.v === COOKIE_VERSION ? parseStoredStudioLook(record.l) : null
  if (parts === null || look === null) return null
  return { workspaceId: parts[0], user: parts[1], look }
}

function hasStudioLookCookie(): boolean {
  return document.cookie.split('; ').some((entry) => entry.startsWith(`${STUDIO_LOOK_COOKIE}=`))
}

/** Deletes the copy; a no-op when there is none. */
export function clearStudioLookCookie(): void {
  if (hasStudioLookCookie()) writeCookie(STUDIO_LOOK_COOKIE, '', COOKIE_EXPIRED_S)
}

/** Keeps `look` for the next first paint in this scope; a look too big for the cap deletes the old copy instead. */
export function writeStudioLookCookie(workspaceId: string, userId: string | null | undefined, look: StudioLook): void {
  const value = studioLookCookieValue(workspaceId, userId, look)
  if (value === null) {
    clearStudioLookCookie()
    return
  }
  writeCookie(STUDIO_LOOK_COOKIE, value, UI_STYLE_COOKIE_MAX_AGE_S)
}
