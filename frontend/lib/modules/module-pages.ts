/**
 * PRD-288 §10.4 and §11.5 — which page an address under `/m/<namespace>/<slug>/` opens, and of which kind.
 *
 * The rest of the address after the module's own (`[[...rest]]`) is the page's `path`: '' for the
 * module's own page. A `screens` part's pages count: a built-in part's are built-in pages (Wave 2), a data
 * part's are described pages (Wave 3, §11.5). A part of any other socket or form has none, and a row from a
 * server older than Wave 2 sends no `pages` at all, which reads as none. A part that is left out
 * (`left_out_for` names a module that is absent) has no pages: the server's menu gives them no entry, and
 * the browser does not draw them. A path no page names opens the host's own page, as it did before Wave 2.
 */
import type { ModulePart, ModulePartPage, ModuleRow } from './types'

const BUILT_IN = 'built-in'
const DATA = 'data'
const SCREENS = 'screens'

/** The page path an address names, from the route's `rest` segments. */
export function pagePathOf(rest: unknown): string {
  if (Array.isArray(rest)) return rest.map(String).join('/')
  return typeof rest === 'string' ? rest : ''
}

function isPage(value: unknown): value is ModulePartPage {
  if (typeof value !== 'object' || value === null) return false
  const page = value as Record<string, unknown>
  return typeof page.id === 'string' && typeof page.path === 'string' && typeof page.label === 'string'
}

/** A part is left out while the module it waits for is absent; read defensively, an absent field is in. */
function isLeftOut(part: ModulePart): boolean {
  return part.left_out_for !== null && part.left_out_for !== undefined
}

/** What draws a page: built-in code this build registered, or a page document (§11.4). */
export type ModulePageKind = 'built-in' | 'described'

/** A page of the row, with its kind. */
export interface KindedPage {
  readonly kind: ModulePageKind
  readonly page: ModulePartPage
}

/** The kind of the pages a part names, or null for a part whose pages are not drawn. */
function kindOf(part: ModulePart): ModulePageKind | null {
  if (part.form === BUILT_IN) return 'built-in'
  return part.form === DATA && part.socket === SCREENS ? 'described' : null
}

function pagesOfPart(part: ModulePart): readonly KindedPage[] {
  const kind = kindOf(part)
  if (kind === null || isLeftOut(part) || !Array.isArray(part.pages)) return []
  return part.pages.filter(isPage).map((page) => ({ kind, page }))
}

/** Every page of the row's parts that are in, built-in and described, in the manifest's order. */
export function modulePagesOf(row: Pick<ModuleRow, 'parts'>): readonly KindedPage[] {
  return row.parts.flatMap(pagesOfPart)
}

/** The page whose path is `path`, with its kind, or null when none names it. */
export function modulePageAt(row: Pick<ModuleRow, 'parts'>, path: string): KindedPage | null {
  return modulePagesOf(row).find(({ page }) => page.path === path) ?? null
}
