'use client'

/**
 * PRD-286 Wave 2 — Your apps: the connected apps of `GET /api/tools/connected`. PRD-315 4.3: it is the first list on
 * the page and shows its first rows, then Show more. The search runs over every connected app, shown or not.
 */
import type { ReactNode } from 'react'

import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import type { ViewMode } from '@/hooks/use-view-mode'
import { AppGrid, SectionHeading } from './app-grid'
import type { AppView } from './app-view'
import { ConnectedAppCard } from './connected-app-card'
import { NO_APPS_CONNECTED, NO_CONNECTED_MATCH, YOUR_APPS_TITLE } from './copy'
import { LoadFailedBlock } from './developer-parts'

/** Three rows of four on a wide screen, and what each Show more adds. */
export const YOUR_APPS_FIRST = 12

interface YourAppsProps {
  readonly apps: readonly AppView[]
  /** Name / Updated: it orders this list only, so it sits in this heading row. */
  readonly sort?: ReactNode
  readonly viewMode: ViewMode
  readonly loading: boolean
  readonly error?: boolean
  readonly onRetry?: () => void
  /** True while the search box filters the list. */
  readonly searching: boolean
  readonly onOpen: (app: AppView) => void
}

export function YourAppsSection({ apps, viewMode, loading, error, onRetry, searching, onOpen, sort }: YourAppsProps) {
  const rows = useFirstRows(apps, YOUR_APPS_FIRST)
  return (
    <section className="space-y-4" data-testid="your-apps">
      <SectionHeading title={YOUR_APPS_TITLE} count={loading || error ? undefined : apps.length} actions={sort} />
      {!loading && error ? (
        <LoadFailedBlock onRetry={onRetry ?? (() => {})} testId="your-apps-load-error" />
      ) : !loading && apps.length === 0 ? (
        <p className="text-sm text-muted-foreground">{searching ? NO_CONNECTED_MATCH : NO_APPS_CONNECTED}</p>
      ) : (
        <>
          <AppGrid viewMode={viewMode}>
            {rows.shown.map((app, index) => (
              <ConnectedAppCard key={app.name} app={app} viewMode={viewMode} index={index % YOUR_APPS_FIRST} onOpen={onOpen} />
            ))}
          </AppGrid>
          <ShowMore list={rows} testId="your-apps-more" />
        </>
      )}
    </section>
  )
}
