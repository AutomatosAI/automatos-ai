'use client'

/**
 * PRD-288 §10.4 (US-203) — what /m/<namespace>/<slug>/<path> draws.
 *
 * It loads the module's row as the host's own page does (useModule: one query, shared with it).
 * When a built-in part of the row names a page at `path`, the built-in page draws
 * (./built-in-page.tsx). Otherwise, and while the row loads, fails or is unknown, the host's own
 * page draws exactly as before Wave 2: for a path no page names, for a module with no built-in
 * page, and for a row from an older server that sends no `pages`.
 */
import { BuiltInPage } from '@/components/modules/built-in-page'
import { ModulePlainPage } from '@/components/modules/module-plain-page'
import { useModule } from '@/hooks/use-modules'
import { builtInPageAt } from '@/lib/modules/module-pages'

export function ModulePageHost({ moduleId, path }: { moduleId: string; path: string }) {
  const { data: row } = useModule(moduleId)
  const page = row ? builtInPageAt(row, path) : null
  if (!row || page === null) return <ModulePlainPage moduleId={moduleId} path={path} />
  return <BuiltInPage row={row} page={page} />
}
