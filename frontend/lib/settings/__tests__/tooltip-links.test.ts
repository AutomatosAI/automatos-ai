/**
 * A help tooltip's `docLink` (lib/tooltips.json) is a path on the docs site, never an address in the app:
 * `components/ui/help-tooltip.tsx` puts the docs site's address in front of it. So a link under `/settings`
 * names one of the docs site's Settings pages, listed here, and not a Settings section or an old tab
 * (PRD-293 removed the tabs; the docs pages are a different list).
 */
import { describe, expect, it } from 'vitest'

import tooltips from '../../tooltips.json'

const UNDER_SETTINGS = '/settings'

/** The Settings pages the docs site has. */
const DOCS_SETTINGS_PAGES: readonly string[] = [
  '/settings',
  '/settings/general',
  '/settings/models',
  '/settings/credentials',
  '/settings/audit-logs',
]

/** Every `docLink` in the file, with the dotted id of the tooltip that holds it. */
function docLinks(node: unknown, path: readonly string[] = []): readonly (readonly [string, string])[] {
  if (node === null || typeof node !== 'object') return []
  return Object.entries(node as Record<string, unknown>).flatMap(([key, value]) => {
    if (key === 'docLink' && typeof value === 'string') return [[path.join('.'), value] as const]
    return docLinks(value, [...path, key])
  })
}

const SETTINGS_LINKS = docLinks(tooltips).filter(([, link]) => link === UNDER_SETTINGS || link.startsWith(`${UNDER_SETTINGS}/`))

/** The page a link names: the path, without a query or a hash. */
function pageOf(link: string): string {
  return link.split(/[?#]/)[0]
}

describe('help tooltips that link to the docs site’s Settings pages', () => {
  it('there are some to check', () => {
    expect(SETTINGS_LINKS.length).toBeGreaterThan(0)
  })

  it.each(SETTINGS_LINKS)('%s links to a docs page that exists (%s)', (_id, link) => {
    expect(DOCS_SETTINGS_PAGES).toContain(pageOf(link))
  })
})
