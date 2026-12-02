/**
 * PRD-288 §10.4 — which built-in page an address under `/m/<namespace>/<slug>/` opens.
 *
 * The rest of the address after the module's own (`[[...rest]]`) is the page's `path`: '' for the
 * module's own page. Only a built-in part's pages count: a part of another form has none, and a
 * row from a server older than Wave 2 sends no `pages` at all, which reads as none. A part that is
 * left out (`left_out_for` names a module that is absent) has no pages: the server's menu gives them
 * no entry, and the browser does not draw them. A path no built-in page names opens the host's own
 * page, as it did before Wave 2.
 */
import type { ModulePart, ModulePartPage, ModuleRow } from './types'

const BUILT_IN = 'built-in'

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

/** Every page the row's built-in parts that are in name, in the manifest's order. */
export function builtInPagesOf(row: Pick<ModuleRow, 'parts'>): readonly ModulePartPage[] {
  return row.parts.flatMap((part) =>
    part.form === BUILT_IN && !isLeftOut(part) && Array.isArray(part.pages) ? part.pages.filter(isPage) : [],
  )
}

/** The built-in page whose path is `path`, or null when none names it. */
export function builtInPageAt(row: Pick<ModuleRow, 'parts'>, path: string): ModulePartPage | null {
  return builtInPagesOf(row).find((page) => page.path === path) ?? null
}
