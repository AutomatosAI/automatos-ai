'use client'

/**
 * PRD-286 Wave 2 — Needs connecting and Your apps, the two sections of Tools & Integrations drawn
 * from `GET /api/tools/connected`. Needs connecting is drawn only when it holds something.
 */
import type { ReactNode } from 'react'

import type { ViewMode } from '@/hooks/use-view-mode'
import { AppGrid, SectionHeading } from './app-grid'
import type { AppView } from './app-view'
import { CatalogueCard } from './catalogue-card'
import { ConnectedAppCard } from './connected-app-card'
import { NEEDS_CONNECTING_TITLE, NO_APPS_CONNECTED, NO_CONNECTED_MATCH, YOUR_APPS_TITLE, neededBy } from './copy'
import type { ConnectPermission } from './use-tools-connect'

export interface ConnectProps {
  readonly permission: ConnectPermission
  readonly connecting: string | null
  readonly onConnect: (app: AppView) => void
}

interface NeedsConnectingProps extends ConnectProps {
  readonly apps: readonly AppView[]
  readonly viewMode: ViewMode
  readonly onOpen: (app: AppView) => void
}

export function NeedsConnectingSection({ apps, viewMode, onOpen, ...connect }: NeedsConnectingProps) {
  if (apps.length === 0) return null
  return (
    <section className="space-y-4" data-testid="needs-connecting">
      <SectionHeading title={NEEDS_CONNECTING_TITLE} count={apps.length} />
      <AppGrid viewMode={viewMode}>
        {apps.map((app, index) => (
          <CatalogueCard
            key={app.name}
            app={app}
            viewMode={viewMode}
            index={index}
            onOpen={onOpen}
            note={neededBy(app.agents.map((agent) => agent.name))}
            {...connect}
          />
        ))}
      </AppGrid>
    </section>
  )
}

interface YourAppsProps {
  readonly apps: readonly AppView[]
  /** Name / Updated: it orders this list only, so it sits in this heading row. */
  readonly sort?: ReactNode
  readonly viewMode: ViewMode
  readonly loading: boolean
  /** True while the search box filters the list. */
  readonly searching: boolean
  readonly onOpen: (app: AppView) => void
}

export function YourAppsSection({ apps, viewMode, loading, searching, onOpen, sort }: YourAppsProps) {
  return (
    <section className="space-y-4" data-testid="your-apps">
      <SectionHeading title={YOUR_APPS_TITLE} count={loading ? undefined : apps.length} actions={sort} />
      {!loading && apps.length === 0 ? (
        <p className="text-sm text-muted-foreground">{searching ? NO_CONNECTED_MATCH : NO_APPS_CONNECTED}</p>
      ) : (
        <AppGrid viewMode={viewMode}>
          {apps.map((app, index) => (
            <ConnectedAppCard key={app.name} app={app} viewMode={viewMode} index={index} onOpen={onOpen} />
          ))}
        </AppGrid>
      )}
    </section>
  )
}
