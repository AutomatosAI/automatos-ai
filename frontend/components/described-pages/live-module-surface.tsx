'use client'

/**
 * PRD-300 §5.2 and §5.14 (US-221): a module's page in the browser, drawn by Data's `PageSurface` with the module
 * page's catalogue (lib/a2ui/module-page-catalog.ts), the same renderer as the dashboards. The surface's facts say
 * whose page it is, so the shared `Stack`, `Columns`, `Heading` and `Text` keep a module page's look. What a button
 * raises goes to the page's host (./page-actions.tsx). A message the renderer refuses draws one sentence and nothing
 * else; the sentence belongs to that message, so a new one that draws clears it.
 *
 * Imported only through ./module-page-surface.tsx, which loads it in the browser.
 */
import { useCallback, useMemo, useState } from 'react'

import { PageSurface } from '@/components/a2ui/page-surface'
import { SurfaceFactsContext, type SurfaceFacts } from '@/components/dashboards/tiles/surface-context'
import { modulePageCatalog } from '@/lib/a2ui/module-page-catalog'
import type { PageMessage } from '@/lib/dashboards/types'
import { PAGE_SURFACE_REFUSED } from '@/lib/described-pages/labels'

import { usePageActionHost } from './page-actions'

export interface ModulePageSurfaceProps {
  /** The page: one `createSurface` message, as the page answer gave it. */
  readonly message: PageMessage
}

const MODULE_FACTS: SurfaceFacts = Object.freeze({ look: 'module', width: null, appOfFeed: Object.freeze({}) })

export function LiveModuleSurface({ message }: ModulePageSurfaceProps) {
  const messages = useMemo(() => [message], [message])
  const content = useMemo(() => JSON.stringify(message), [message])
  const [refusedContent, setRefusedContent] = useState<string | null>(null)
  const host = usePageActionHost(message)
  const refused = useCallback(() => setRefusedContent(content), [content])
  return (
    <SurfaceFactsContext.Provider value={MODULE_FACTS}>
      {refusedContent === content && (
        <p role="alert" className="text-sm text-muted-foreground" data-testid="described-page-surface-refused">
          {PAGE_SURFACE_REFUSED}
        </p>
      )}
      {host.notice && (
        <p role="status" className="text-sm text-muted-foreground" data-testid="described-page-notice">
          {host.notice}
        </p>
      )}
      <PageSurface catalog={modulePageCatalog} messages={messages} onProblem={refused} onAction={host.onAction} />
      {host.confirmation}
    </SurfaceFactsContext.Provider>
  )
}
