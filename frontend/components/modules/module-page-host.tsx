'use client'

/**
 * PRD-288 §10.4 (US-203) and §11.7 — what /m/<namespace>/<slug>/<path> draws.
 *
 * It loads the module's row as the host's own page does (useModule: one query, shared with it).
 * When a part of the row names a page at `path`, that page draws: a built-in page from the screen this
 * build registered (./built-in-page.tsx), a described page from its document
 * (components/described-pages/described-page.tsx). Otherwise, and while the row loads, fails or is
 * unknown, the host's own page draws exactly as before Wave 2: for a path no page names, for a module
 * with no page, and for a row from an older server that sends no `pages`.
 */
import { BuiltInPage } from '@/components/modules/built-in-page'
import { DescribedPage } from '@/components/described-pages/described-page'
import { ModulePlainPage } from '@/components/modules/module-plain-page'
import { useModule } from '@/hooks/use-modules'
import { modulePageAt } from '@/lib/modules/module-pages'

export function ModulePageHost({ moduleId, path }: { moduleId: string; path: string }) {
  const { data: row } = useModule(moduleId)
  const found = row ? modulePageAt(row, path) : null
  if (!row || found === null) return <ModulePlainPage moduleId={moduleId} path={path} />
  if (found.kind === 'built-in') return <BuiltInPage row={row} page={found.page} />
  return <DescribedPage row={row} page={found.page} />
}
