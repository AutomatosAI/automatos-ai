/**
 * PRD-291 §4.10 (US-204) — the Knowledge Base page's five sections and their addresses. The page stays under
 * `/documents` (D11); each section is an address of its own, the same ones the served menu's sub-entries point at
 * (`orchestrator/services/core_menu/entries.py`, `lib/menu/README.md`). The page reads its section from the
 * address (`components/documents/sections/use-knowledge-section.ts`); nothing holds it in state.
 */

/** What the menu calls the page the sections are in: each section's head says it over its own name (PRD-315 8.1). */
export const KNOWLEDGE_BASE_NAME = 'Knowledge Base'

/** The Knowledge Base page, which is also the Documents section. */
export const KNOWLEDGE_BASE_HREF = '/documents'

/** The sections, in the order the page and the menu list them. */
export const KB_SECTIONS = ['documents', 'database', 'codegraph', 'knowledge-graph', 'memory'] as const

export type KbSection = (typeof KB_SECTIONS)[number]

/** The section `/documents` shows, and the one an unknown address ends on. */
export const DEFAULT_KB_SECTION: KbSection = 'documents'

export const KB_SECTION_LABELS: Readonly<Record<KbSection, string>> = Object.freeze({
  documents: 'Documents',
  database: 'Database',
  codegraph: 'CodeGraph',
  'knowledge-graph': 'Knowledge Graph',
  memory: 'Memory',
})

/** The segment after `/documents` for each section; Documents has none. */
const SECTION_SEGMENTS: Readonly<Record<KbSection, string>> = Object.freeze({
  documents: '',
  database: 'database',
  codegraph: 'codegraph',
  'knowledge-graph': 'knowledge-graph',
  memory: 'memory',
})

const QUERY_OR_HASH = /[?#]/
const TRAILING_SLASHES = /\/+$/

/** The section's address: `/documents` for Documents, `/documents/<segment>` for the others. */
export function sectionHref(section: KbSection): string {
  const segment = SECTION_SEGMENTS[section]
  return segment === '' ? KNOWLEDGE_BASE_HREF : `${KNOWLEDGE_BASE_HREF}/${segment}`
}

/** The one segment after `/documents` in a pathname ('' for the page itself), or null when there is not exactly one. */
function segmentOfPath(pathname: string): string | null {
  const path = pathname.split(QUERY_OR_HASH)[0].replace(TRAILING_SLASHES, '')
  if (path === KNOWLEDGE_BASE_HREF) return ''
  const prefix = `${KNOWLEDGE_BASE_HREF}/`
  if (!path.startsWith(prefix)) return null
  const rest = path.slice(prefix.length)
  return rest.includes('/') ? null : rest
}

/**
 * The section a pathname or a segment names, or null when it names none.
 *
 * A value that starts with `/` is a pathname (`/documents/database`; a query, a hash and a trailing slash are
 * ignored). Anything else is the segment after `/documents` (`database`; `''` is Documents). An unknown segment, a
 * deeper path and a path outside `/documents` give null; the page shows Documents for them.
 */
export function sectionOf(pathOrSegment: string | null | undefined): KbSection | null {
  if (pathOrSegment === null || pathOrSegment === undefined) return null
  const segment = pathOrSegment.startsWith('/') ? segmentOfPath(pathOrSegment) : pathOrSegment
  if (segment === null) return null
  return KB_SECTIONS.find((section) => SECTION_SEGMENTS[section] === segment) ?? null
}
