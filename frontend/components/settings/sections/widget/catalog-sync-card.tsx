'use client'

/**
 * PRD-293 US-409 — the catalog sync, in the side column: what it does, the Shopify catalog's last run (products
 * and variants indexed, relations, how long it took) and Sync now. It is drawn for every site: Shopify is reached
 * through the workspace's own connection, not the site's type, and the server says when it is not connected.
 * Read-only, the facts without the button.
 */
import { SideCard } from '@/components/settings/parts/section-frame'
import { getShopifySyncStatus, startShopifySync } from '@/lib/sites/api'
import {
  CATALOG_EDGES, CATALOG_LOADING, CATALOG_NEVER, CATALOG_NODES, CATALOG_NOTE, CATALOG_SYNC, CATALOG_SYNCING,
  CATALOG_TITLE, LAST_DURATION, SYNC_LINE, SYNC_TITLE,
} from './copy'
import { StartButton, SyncCard, SyncFacts, SyncLines, SyncNote, countWords, durationWords } from './sync-parts'
import { useSyncRun } from './use-sync-run'

/** A catalog run takes about 45 seconds; one still running after five minutes did not finish. */
const STUCK_AFTER_SECONDS = 300

export function SyncIntroCard() {
  return (
    <SideCard title={SYNC_TITLE} testId="sync-intro">
      <p className="m-0 text-[13px] leading-normal text-muted-foreground">{SYNC_LINE}</p>
    </SideCard>
  )
}

export interface SyncCardOwnProps {
  readonly workspaceId: string | null
  readonly readOnly: boolean
}

export function CatalogSyncCard({ workspaceId, readOnly }: SyncCardOwnProps) {
  const run = useSyncRun('catalog', workspaceId, getShopifySyncStatus, STUCK_AFTER_SECONDS)
  const status = run.status
  return (
    <SyncCard title={CATALOG_TITLE} testId="catalog-sync" run={run}>
      {status?.status === 'complete' && (
        <SyncFacts facts={[
          [CATALOG_NODES, countWords(status.node_count)],
          [CATALOG_EDGES, countWords(status.edge_count)],
          [LAST_DURATION, durationWords(status.duration_seconds)],
        ]} />
      )}
      <SyncLines run={run} loadingWords={CATALOG_LOADING} neverWords={CATALOG_NEVER} />
      {!readOnly && (
        <StartButton run={run} label={CATALOG_SYNC} busyLabel={CATALOG_SYNCING}
          onStart={() => { void run.start(startShopifySync) }} />
      )}
      <SyncNote>{CATALOG_NOTE}</SyncNote>
    </SyncCard>
  )
}
