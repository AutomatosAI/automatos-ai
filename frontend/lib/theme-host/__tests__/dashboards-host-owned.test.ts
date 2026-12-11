/**
 * PRD-300 US-207 — /dashboards is a page core owns: no installed theme can replace it. The list is HOST_OWNED_ROUTES
 * on both sides (contract.py's twin is held equal by validator-parity.test.ts); here, the hello package naming
 * /dashboards as its own page is refused for that reason and no other, and a page below it is refused too.
 */
import { readFileSync } from 'fs'
import path from 'path'
import { describe, expect, it } from 'vitest'

import { HOST_OWNED_ROUTES, validateManifest } from '../package-manifest'

const PACKAGE_DIR = path.resolve(__dirname, '../../../../orchestrator/tests/fixtures/themes/hello')
const HELLO: Record<string, unknown> = JSON.parse(readFileSync(path.join(PACKAGE_DIR, 'theme.json'), 'utf8'))

function codesFor(pages: Record<string, unknown>): string[] {
  return validateManifest({ ...HELLO, pages }).errors.map((error) => error.code)
}

describe('PRD-300 — /dashboards is the host’s', () => {
  it('is in the host-owned routes', () => {
    expect(HOST_OWNED_ROUTES).toContain('/dashboards')
  })

  it('refuses a theme page at /dashboards, or below it, as a host page', () => {
    expect(codesFor({ '/dashboards': { mode: 'own' } })).toEqual(['HOST_OWNED_PAGE'])
    expect(codesFor({ '/dashboards/abc': { mode: 'own' } })).toEqual(['HOST_OWNED_PAGE'])
  })

  it('still accepts the hello package as it is', () => {
    expect(validateManifest(HELLO).errors).toEqual([])
  })
})
