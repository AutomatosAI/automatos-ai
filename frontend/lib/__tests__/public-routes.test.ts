// @vitest-environment node
/**
 * PRD-277 US-502 — the public routes are one list (lib/public-routes.ts): the saas middleware
 * hands it to Clerk's `createRouteMatcher`, and the enterprise middleware and session provider read
 * it with `isPublicPath`. Both readings agree on every path, so a page is public in every edition
 * or in none. Clerk's own matcher (`createPathMatcher`, what `createRouteMatcher` runs) is the
 * reference, as lib/__tests__/marketplace-public-middleware.test.ts uses it.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { createPathMatcher } from '@clerk/shared/pathMatcher'
import { describe, expect, it } from 'vitest'

import { PUBLIC_ROUTES, STATELESS_PUBLIC_ROUTES, isPublicPath, isStatelessPublicPath } from '@/lib/public-routes'

const PATHS = [
  '/', '/chat', '/agents', '/sign-in', '/sign-in/factor-one', '/sign-inx', '/sign-up',
  '/auth', '/auth/signin', '/auth/signin/factor-one', '/auth/signin-extra',
  '/auth/signup', '/auth/signup/verify', '/auth/signups',
  '/reset-password',
  '/sso-callback', '/accept-invitation/abc', '/api/webhooks', '/api/webhooks/clerk', '/api/themes/files/a/b.js',
  '/api/themes/files', '/api/chat', '/verify', '/verify/abc', '/verify-email', '/verification',
  '/.well-known/apple-app-site-association', '/.well-known/assetlinks.json', '/.well-known/other',
  '/go/pair', '/go/pairing', '/go', '/marketplace', '/marketplace/publish', '/marketplaces', '/team',
  '/safe-mode', '/safe-mode/test', '/safe-mode/extra', '/safe-mode-other', '/safe-mode-debug',
]

describe('the public routes', () => {
  it("are read by isPublicPath exactly as Clerk's matcher reads them", () => {
    const clerk = createPathMatcher([...PUBLIC_ROUTES])
    expect(PATHS.map((each) => [each, isPublicPath(each)])).toEqual(PATHS.map((each) => [each, clerk(each)]))
  })

  it('matches /safe-mode as an exact path while keeping sibling paths protected', () => {
    const clerk = createPathMatcher([...PUBLIC_ROUTES])
    expect(isPublicPath('/safe-mode')).toBe(true)
    expect(clerk('/safe-mode')).toBe(true)
    for (const protectedPath of ['/safe-mode/test', '/safe-mode/extra', '/safe-mode-other', '/safe-mode-debug']) {
      expect(isPublicPath(protectedPath), protectedPath).toBe(false)
      expect(clerk(protectedPath), protectedPath).toBe(false)
    }
  })

  it('allow legacy auth routes without exposing /auth or near-miss prefixes', () => {
    for (const allowed of ['/auth/signin', '/auth/signin/factor-one', '/auth/signup', '/auth/signup/verify']) {
      expect(isPublicPath(allowed), allowed).toBe(true)
    }
    for (const protectedPath of ['/auth', '/auth/signin-extra', '/auth/signups']) {
      expect(isPublicPath(protectedPath), protectedPath).toBe(false)
    }
  })

  it('use only the two shapes isPublicPath reads: an exact path, or a prefix and (.*)', () => {
    for (const pattern of PUBLIC_ROUTES) {
      const prefix = pattern.endsWith('(.*)') ? pattern.slice(0, -4) : pattern
      expect(prefix, pattern).not.toMatch(/[()*:?[\]]/)
    }
  })

  it('are the list both middlewares use', () => {
    const middleware = readFileSync(path.resolve(__dirname, '..', '..', 'middleware.ts'), 'utf8')
    expect(middleware).toContain('createRouteMatcher([...PUBLIC_ROUTES])')
    expect(middleware).toContain('isPublicPath(request.nextUrl.pathname)')
    expect(isPublicPath(null)).toBe(false)
  })

  it('splits stateless public routes (/verify, /verify/(.*), /go/pair, /safe-mode) from session-aware public routes', () => {
    expect(STATELESS_PUBLIC_ROUTES).toEqual(['/verify', '/verify/(.*)', '/go/pair', '/safe-mode'])
    expect(['/go/pair', '/verify', '/verify/abc', '/safe-mode'].map(isStatelessPublicPath)).toEqual([
      true, true, true, true,
    ])
    expect([
      '/marketplace', '/verify-email', '/go/pairing', '/safe-mode/test', '/safe-mode-other', '/agents', null,
    ].map(isStatelessPublicPath)).toEqual([
      false, false, false, false, false, false, false,
    ])
  })

  it('enforces that every emergency recovery route is stateless public while /marketplace stays session-aware', () => {
    const emergencyRecoveryRoutes = ['/safe-mode'] as const
    for (const route of emergencyRecoveryRoutes) {
      expect(STATELESS_PUBLIC_ROUTES, `${route} must be in STATELESS_PUBLIC_ROUTES`).toContain(route)
      expect(isPublicPath(route), `${route} must be public`).toBe(true)
      expect(isStatelessPublicPath(route), `${route} must be stateless public`).toBe(true)
    }
    expect(isPublicPath('/marketplace')).toBe(true)
    expect(isStatelessPublicPath('/marketplace')).toBe(false)
  })
})
