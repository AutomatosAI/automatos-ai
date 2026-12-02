/**
 * Written by frontend/scripts/modules/generate-built-in-pages.js before every `next dev` and
 * `next build` (package.json predev and prebuild). Do not edit it by hand: the generator writes
 * it again, and lib/__tests__/prd288-no-ee-in-core.test.ts holds it to what the generator writes.
 *
 * PRD-288 10.4: the built-in pages this build ships, a map from `<module id>/<page id>` to the
 * screen's lazy import. It is committed empty. A build with a `frontend/ee/` folder writes it from
 * that folder's `<folder>/pages.ts` files, each exporting MODULE_ID and PAGES. It is the one file
 * of core that may import `frontend/ee/`, so an app with that folder deleted still builds.
 */
import { builtInPageKey, builtInPageMap, type BuiltInScreenLoader } from './built-in-page-map'

/** Every built-in page this build ships, by `<module id>/<page id>`. */
export const BUILT_IN_PAGES: ReadonlyMap<string, BuiltInScreenLoader> = builtInPageMap([])

/** The screen this build ships for a module's page, or null when it ships none. */
export function builtInScreen(moduleId: string, pageId: string): BuiltInScreenLoader | null {
  return BUILT_IN_PAGES.get(builtInPageKey(moduleId, pageId)) ?? null
}
