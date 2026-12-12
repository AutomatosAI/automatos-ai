/**
 * PRD-301 US-204, D18 — Studio's look on the first paint: the server's read within the installed theme
 * boot's 300 ms rule, else this user's cookie copy, else nothing.
 *
 * - Only under the Studio style: Classic and an installed theme ask nothing and paint nothing.
 * - In time, the answer's look paints (both tones, the attributes), naming the copy's workspace to the
 *   backend; a 401/403/404, or a look of null, paints nothing (the copy is not used).
 * - Late or failed, the copy paints, but only when it names this user; another user's paints nothing.
 * - The copy keeps no tokens (they are derived again) and stays under STUDIO_LOOK_COOKIE_MAX_BYTES; a
 *   tampered copy is no copy.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

// The hosted edition: the copy must name the Clerk user the session is (the local edition's is NO_USER).
vi.mock('@/lib/auth-edition', async (importOriginal) => ({ ...(await importOriginal<object>()), isSaaS: true, isLocal: false }))
vi.mock('@/lib/edition-name', async (importOriginal) => ({ ...(await importOriginal<object>()), isEnterprise: false }))

import type { BootCaller } from '@/lib/theme-host/boot-server'

import { STUDIO_LOOK_SCHEMA, type ResolvedStudioLook, type StudioLook } from '../contract'
import {
  clearStudioLookCookie,
  parseStudioLookCookie,
  STUDIO_LOOK_COOKIE,
  STUDIO_LOOK_COOKIE_MAX_BYTES,
  studioLookCookieValue,
  writeStudioLookCookie,
} from '../cookie'
import { resolveStudioLookFirstPaint, STUDIO_LOOK_RESOLVED_PATH } from '../first-paint-server'
import { deriveStudioTokens } from '../tokens'

const WORKSPACE = '6f1c2a9e-4b7d-4e2a-9c1f-0a2b3c4d5e6f'
const USER = 'user_abc'
const LIGHT = { accent: '#2457c5', background: '#ffffff', surface: '#f7f7f8', text: '#111318', border: '#6b6f78' }
const DARK = { accent: '#8fb0ff', background: '#101217', surface: '#181b22', text: '#eef0f4', border: '#7d8290' }

const LOOK: StudioLook = {
  schema: STUDIO_LOOK_SCHEMA,
  preset: 'plain',
  colours: { light: LIGHT, dark: DARK, tokens: deriveStudioTokens(LIGHT, DARK) },
  fonts: { body: 'geist', heading: 'geist', code: 'geist-mono', headingWeight: 600, headingCase: 'as-written' },
  shape: { radius: 6, borderWidth: 1, shadow: 'none' },
  density: 'standard',
  motion: 'full',
}

const RESOLVED: ResolvedStudioLook = {
  schema: STUDIO_LOOK_SCHEMA,
  look: LOOK,
  sources: { colours: 'workspace', fonts: 'workspace', shape: 'workspace', density: 'studio', motion: 'studio' },
  tokens: LOOK.colours?.tokens ?? null,
}

const caller = (user = USER): BootCaller => ({ user, credential: async () => ({ ok: true, authorization: 'Bearer t' }) })

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

function cookies(values: Readonly<Record<string, string>>) {
  return (name: string) => values[name]
}

const copyOf = (look: StudioLook, user = USER) => ({ [STUDIO_LOOK_COOKIE]: studioLookCookieValue(WORKSPACE, user, look) ?? '' })

afterEach(() => {
  clearStudioLookCookie()
  vi.restoreAllMocks()
})

describe('the cookie copy', () => {
  it('reads back the look, with its tokens derived again, and its scope', () => {
    const value = studioLookCookieValue(WORKSPACE, USER, LOOK)
    expect(value).not.toBeNull()
    expect((value ?? '').length).toBeLessThanOrEqual(STUDIO_LOOK_COOKIE_MAX_BYTES)
    expect(decodeURIComponent(value ?? '')).not.toContain('--background')
    expect(parseStudioLookCookie(value)).toEqual({ workspaceId: WORKSPACE, user: USER, look: LOOK })
  })

  it('is no copy when tampered with', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const value = decodeURIComponent(studioLookCookieValue(WORKSPACE, USER, LOOK) ?? '')
    expect(parseStudioLookCookie(encodeURIComponent(value.replace('"radius":6', '"radius":600')))).toBeNull()
    expect(parseStudioLookCookie(encodeURIComponent(value.replace(WORKSPACE, `${WORKSPACE}"`)))).toBeNull()
    expect(parseStudioLookCookie('%E0%A4%A')).toBeNull()
    expect(parseStudioLookCookie(undefined)).toBeNull()
  })

  it('is written by the one cookie writer, and deleted for a look of null', () => {
    writeStudioLookCookie(WORKSPACE, USER, LOOK)
    expect(document.cookie).toContain(`${STUDIO_LOOK_COOKIE}=`)
    clearStudioLookCookie()
    expect(document.cookie).not.toContain(`${STUDIO_LOOK_COOKIE}=`)
  })
})

describe('resolveStudioLookFirstPaint', () => {
  it('asks nothing and paints nothing outside Studio', async () => {
    const fetchBoot = vi.fn(async () => json(RESOLVED))
    for (const style of ['classic', 'theme:install:0b7e4c1a-9f3d-4c2e-8a51-3d2f6b7a9c10'] as const) {
      expect(await resolveStudioLookFirstPaint(style, cookies({}), { caller: async () => caller(), fetchBoot })).toBeNull()
    }
    expect(fetchBoot).not.toHaveBeenCalled()
  })

  it("paints the answer's look in both tones, naming the copy's workspace", async () => {
    const fetchBoot = vi.fn<(url: string, init: RequestInit) => Promise<Response>>(async () => json(RESOLVED))
    const paint = await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK)), { caller: async () => caller(), fetchBoot })
    expect(paint?.css).toContain(`html.studio{--background:${RESOLVED.tokens?.light['--background']};`)
    expect(paint?.css).toContain(`html.studio.dark{--background:${RESOLVED.tokens?.dark['--background']};`)
    expect(paint?.attributes).toEqual({ 'data-look-motion': 'full', 'data-look-heading-case': 'as-written' })
    const [url, init] = fetchBoot.mock.calls[0]
    expect(url.endsWith(STUDIO_LOOK_RESOLVED_PATH)).toBe(true)
    expect(init.headers).toMatchObject({ Authorization: 'Bearer t', 'X-Workspace-ID': WORKSPACE })
  })

  it('paints nothing for a look of null or a 404, whatever the copy holds', async () => {
    const empty = { ...RESOLVED, look: null, tokens: null }
    const none = await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK)), { caller: async () => caller(), fetchBoot: async () => json(empty) })
    const missing = await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK)), { caller: async () => caller(), fetchBoot: async () => json({}, 404) })
    expect([none, missing]).toEqual([null, null])
  })

  it("paints this user's copy when the read fails or is late, and never another user's", async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const late = () => new Promise<Response>(() => undefined)
    const deps = { caller: async () => caller(), fetchBoot: late, timeoutMs: 5 }
    const mine = await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK)), deps)
    expect(mine?.css).toContain('html.studio{')
    const broken = await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK)), { ...deps, fetchBoot: async () => json({}, 500) })
    expect(broken?.css).toBe(mine?.css)
    const theirs = await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK, 'user_other')), deps)
    expect(theirs).toBeNull()
  })

  it('refuses an answer off the contract and falls back to the copy', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const odd = { ...RESOLVED, look: { ...LOOK, shape: { ...LOOK.shape, radius: 99 } } }
    const paint = await resolveStudioLookFirstPaint('studio', cookies({}), { caller: async () => caller(), fetchBoot: async () => json(odd) })
    expect(paint).toBeNull()
  })

  it('paints nothing for a signed-out request', async () => {
    const fetchBoot = vi.fn(async () => json(RESOLVED))
    expect(await resolveStudioLookFirstPaint('studio', cookies(copyOf(LOOK)), { caller: async () => null, fetchBoot })).toBeNull()
    expect(fetchBoot).not.toHaveBeenCalled()
  })
})
