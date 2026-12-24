'use client'

/**
 * PRD-293 US-409 — a site opened in place (`?open=<id>`). The main column: its head, then its cart-idle and
 * callback forms. The side column: the widget's key, the callback test, the catalog and order syncs and, for a
 * Shopify site, its store. Nothing in the side column takes part in Save.
 */
import type { Site } from '@/lib/sites/types'
import { CallbackCard } from './callback-card'
import { CallbackTestCard } from './callback-test-card'
import { CartIdleCard } from './cart-idle-card'
import { CatalogSyncCard, SyncIntroCard } from './catalog-sync-card'
import { OrdersSyncCard } from './orders-sync-card'
import { ShopifyStoreCard } from './shopify-store-card'
import { SiteHead } from './site-head'
import { callbackToSave, cartIdleOf } from './site-model'
import { useCallbackChannels } from './use-callback-channels'
import type { SiteEditing } from './use-site-edits'
import type { SitesRead } from './use-sites-read'
import { WidgetKeyCard } from './widget-key-card'

export interface OpenSiteMainProps {
  readonly site: Site
  readonly editing: SiteEditing
  readonly saveSettings: SitesRead['saveSettings']
  readonly readOnly: boolean
}

export function OpenSiteMain({ site, editing, saveSettings, readOnly }: OpenSiteMainProps) {
  const channels = useCallbackChannels()
  const { edits } = editing
  return (
    <>
      <SiteHead site={site} />
      <CartIdleCard
        site={site} edits={edits.cartIdle[site.id]} readOnly={readOnly}
        onEdit={(patch) => editing.editCartIdle(site, patch)}
        onSaveEnabled={(enabled) => saveSettings(site.id, { cart_idle: { ...cartIdleOf(site), enabled } })}
      />
      <CallbackCard
        site={site} edits={edits.callback[site.id]} channels={channels} readOnly={readOnly}
        onEdit={(destinations) => editing.editCallback(site, destinations)}
        onSaveEnabled={(enabled) => saveSettings(site.id, { callback: callbackToSave(site, { enabled }) })}
      />
    </>
  )
}

export interface OpenSiteSideProps {
  readonly site: Site
  /** The site's callback has unsaved changes. */
  readonly callbackUnsaved: boolean
  readonly readOnly: boolean
}

export function OpenSiteSide({ site, callbackUnsaved, readOnly }: OpenSiteSideProps) {
  const workspaceId = site.workspace_id ?? null
  return (
    <>
      <WidgetKeyCard />
      {!readOnly && <CallbackTestCard site={site} unsaved={callbackUnsaved} />}
      <SyncIntroCard />
      <CatalogSyncCard workspaceId={workspaceId} readOnly={readOnly} />
      <OrdersSyncCard workspaceId={workspaceId} readOnly={readOnly} />
      {site.type === 'shopify' && <ShopifyStoreCard site={site} />}
    </>
  )
}
