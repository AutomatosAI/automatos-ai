import { isSaaS } from '@/lib/auth-edition'
import { isEnterprise } from '@/lib/edition-name'
import { NO_USER } from '@/lib/look-kit/scope'
import type { CookieReader } from '@/lib/theme-host/boot-types'
import {
  INSTALLED_BOOT_TIMEOUT_MS,
  fetchSessionJson,
  sessionBootCaller,
  type BootCaller,
  type InstalledBootDeps,
} from '@/lib/theme-host/boot-server'
import type { UiStyle } from '@/lib/theme-host/registry-types'
import { STUDIO_STYLE } from '@/lib/ui-style'

import type { StudioLook } from './contract'
import { parseStudioLookCookie, STUDIO_LOOK_COOKIE, type StoredStudioLook } from './cookie'
import { STUDIO_WEB_FONTS } from './fonts'
import { studioLookAttributes, studioLookStyleText } from './paint'
import { parseResolvedStudioLook } from './parse'

/**
 * PRD-301 §4.4, D18 (US-204) — Studio's look on the first paint. When the style cookie says Studio, the
 * root layout asks GET /api/themes/studio-look/resolved as the user, under the installed theme boot's
 * rule (boot-server.ts: the same session credential, the same fetch, INSTALLED_BOOT_TIMEOUT_MS). In time,
 * the answer's look is the first paint; a 401, 403 or 404 is no look. When the fetch fails or is late,
 * the cookie copy paints, but only when it is this user's (the scope it names); else default Studio, and
 * the browser's painter repaints once its own read answers.
 *
 * The request names the workspace the copy names (this browser's last one), so a person in several
 * workspaces gets that workspace's look; the backend checks they belong to it. The enterprise edition's
 * layout knows the person only by their session, which a copy cannot be matched to, so there it reads
 * no copy and names no workspace.
 *
 * Everything painted is checked first (safe.ts, through paint.ts): the <style> text holds only known
 * names with values of their own shape, and the attributes only the listed words.
 */

export const STUDIO_LOOK_RESOLVED_PATH = '/api/themes/studio-look/resolved'
const LOG_PREFIX = '[studio-look]'

/** What the root layout renders: the <style> text and the <html> attributes. */
export interface StudioLookFirstPaint {
  readonly css: string
  readonly attributes: Readonly<Record<string, string>>
}

export interface StudioLookFirstPaintDeps extends Pick<InstalledBootDeps, 'fetchBoot' | 'timeoutMs'> {
  readonly caller: () => Promise<BootCaller | null>
}

function defaultDeps(): StudioLookFirstPaintDeps {
  return { caller: sessionBootCaller, fetchBoot: (url, init) => fetch(url, init), timeoutMs: INSTALLED_BOOT_TIMEOUT_MS }
}

/** The user part a copy must name to be this caller's: the Clerk user (SaaS), the local operator; none in enterprise. */
function expectedUser(caller: BootCaller): string | null {
  if (isEnterprise) return null
  return isSaaS ? caller.user : NO_USER
}

/** The cookie's copy when it is this caller's; null otherwise. */
export function trustedCopy(value: string | undefined, caller: BootCaller): StoredStudioLook | null {
  const expected = expectedUser(caller)
  const stored = expected === null ? null : parseStudioLookCookie(value)
  return stored !== null && stored.user === expected ? stored : null
}

/** The first paint of `look`; null for no look (default Studio, nothing painted). */
export function studioLookFirstPaint(look: StudioLook | null): StudioLookFirstPaint | null {
  if (look === null) return null
  return { css: studioLookStyleText(look, STUDIO_WEB_FONTS), attributes: studioLookAttributes(look) }
}

async function fetchResolvedLook(caller: BootCaller, copy: StoredStudioLook | null, deps: StudioLookFirstPaintDeps): Promise<StudioLook | null | undefined> {
  const credential = await caller.credential()
  if (!credential.ok) return undefined
  const read = { authorization: credential.authorization, cookie: credential.cookie, workspaceId: copy?.workspaceId }
  const body = await fetchSessionJson(STUDIO_LOOK_RESOLVED_PATH, read, deps)
  if (body === null) return null
  const resolved = parseResolvedStudioLook(body)
  if (resolved === null) throw new Error(`GET ${STUDIO_LOOK_RESOLVED_PATH} answered off the contract`)
  return resolved.look
}

/**
 * The first paint of Studio's look for this request, or null (paint nothing). Never throws: a failed or
 * late read paints the user's cookie copy, and is logged.
 */
export async function resolveStudioLookFirstPaint(
  style: UiStyle,
  readCookie: CookieReader,
  overrides: Partial<StudioLookFirstPaintDeps> = {},
): Promise<StudioLookFirstPaint | null> {
  if (style !== STUDIO_STYLE) return null
  const deps: StudioLookFirstPaintDeps = { ...defaultDeps(), ...overrides }
  const caller = await deps.caller()
  if (caller === null) return null
  const copy = trustedCopy(readCookie(STUDIO_LOOK_COOKIE), caller)
  try {
    const look = await fetchResolvedLook(caller, copy, deps)
    return studioLookFirstPaint(look === undefined ? null : look)
  } catch (error) {
    console.error(LOG_PREFIX, 'the resolved look did not answer in time; the cookie copy paints, if any', error)
    return studioLookFirstPaint(copy?.look ?? null)
  }
}
