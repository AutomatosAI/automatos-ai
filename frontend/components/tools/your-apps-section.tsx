'use client'

/**
 * PRD-286 Wave 2 — Your apps: the connected apps of `GET /api/tools/connected`. PRD-315 4.3: it is the first list on
 * the page and shows its first rows, then Show more. The search runs over every connected app, shown or not.
 */
import { useState, type ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'
import { toast } from 'sonner'

import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import { Button } from '@/components/ui/button'
import { syncComposioConnections, syncedCountOf } from '@/hooks/use-tools-api'
import type { ViewMode } from '@/hooks/use-view-mode'
import { AppGrid, SectionHeading } from './app-grid'
import type { AppView } from './app-view'
import { ConnectedAppCard } from './connected-app-card'
import {
  NO_APPS_CONNECTED,
  NO_CONNECTED_MATCH,
  SYNCING_COMPOSIO,
  SYNC_FROM_COMPOSIO,
  YOUR_APPS_TITLE,
} from './copy'
import { LoadFailedBlock } from './developer-parts'

/** Three rows of four on a wide screen, and what each Show more adds. */
export const YOUR_APPS_FIRST = 12

interface SyncComposioButtonProps {
  readonly onSynced?: () => void
  readonly onStatus?: (message: string | null) => void
}

export function SyncComposioButton({ onSynced, onStatus }: SyncComposioButtonProps) {
  const [syncing, setSyncing] = useState(false)

  const handleSync = async () => {
    setSyncing(true)
    onStatus?.(null)
    try {
      const result = await syncComposioConnections()
      const count = syncedCountOf(result)
      const msg = count === 1 ? 'Synced 1 connection from Composio.' : `Synced ${count} connections from Composio.`
      onStatus?.(msg)
      toast(count > 0 ? 'Composio connections synced' : 'Composio connections up to date', { description: msg })
      onSynced?.()
    } catch (error) {
      const msg = error instanceof Error ? error.message : 'Failed to sync connections from Composio.'
      toast.error('Composio sync failed', { description: msg })
      onStatus?.(`Sync failed: ${msg}`)
    } finally {
      setSyncing(false)
    }
  }

  return (
    <Button
      type="button"
      variant="outline"
      size="sm"
      disabled={syncing}
      onClick={() => void handleSync()}
      data-testid="sync-composio-button"
      className="gap-1.5"
    >
      <RefreshCw className={`h-3.5 w-3.5 ${syncing ? 'animate-spin' : ''}`} />
      {syncing ? SYNCING_COMPOSIO : SYNC_FROM_COMPOSIO}
    </Button>
  )
}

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
  /** PRD-326 US-101: show "Sync from Composio" button for workspace managers. */
  readonly canSyncComposio?: boolean
  readonly onSynced?: () => void
}

export function YourAppsSection({
  apps,
  viewMode,
  loading,
  error,
  onRetry,
  searching,
  onOpen,
  sort,
  canSyncComposio = false,
  onSynced,
}: YourAppsProps) {
  const rows = useFirstRows(apps, YOUR_APPS_FIRST)
  const [syncStatus, setSyncStatus] = useState<string | null>(null)
  const headingActions = (
    <div className="flex flex-wrap items-center gap-2">
      {canSyncComposio && <SyncComposioButton onSynced={onSynced} onStatus={setSyncStatus} />}
      {sort}
    </div>
  )

  return (
    <section className="space-y-4" data-testid="your-apps">
      <SectionHeading title={YOUR_APPS_TITLE} count={loading || error ? undefined : apps.length} actions={headingActions} />
      {syncStatus && (
        <p role="status" data-testid="sync-composio-status" className="text-xs text-muted-foreground">
          {syncStatus}
        </p>
      )}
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
