/**
 * PRD-289 D9, US-108 — /rooms is a page core owns: no installed theme can replace it. The list is HOST_OWNED_ROUTES
 * on both sides (contract.py's twin is held equal by validator-parity.test.ts, and the shared corpus carries the
 * "/rooms" case both validators run); here, the hello package naming /rooms as its own page is refused for that reason
 * and no other, and a page below it is refused too.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { HOST_OWNED_ROUTES, validateManifest } from '../package-manifest'

const PACKAGE_DIR = path.resolve(__dirname, '../../../../orchestrator/tests/fixtures/themes/hello')
const HELLO = JSON.parse(readFileSync(path.join(PACKAGE_DIR, 'theme.json'), 'utf8')) as Record<string, unknown>

function codesFor(pages: Record<string, unknown>): string[] {
  return validateManifest({ ...HELLO, pages }).errors.map((error) => error.code)
}

describe('PRD-289 D9 — /rooms is the host’s', () => {
  it('is in the host-owned routes', () => {
    expect(HOST_OWNED_ROUTES).toContain('/rooms')
  })

  it('refuses a theme page at /rooms, or below it, as a host page', () => {
    expect(codesFor({ '/rooms': { mode: 'own' } })).toEqual(['HOST_OWNED_PAGE'])
    expect(codesFor({ '/rooms/abc': { mode: 'own' } })).toEqual(['HOST_OWNED_PAGE'])
  })

  it('still accepts the hello package as it is', () => {
    expect(validateManifest(HELLO).errors).toEqual([])
  })
})
