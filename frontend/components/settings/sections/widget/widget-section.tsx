'use client'

/**
 * PRD-293 US-409 — Settings → Widget (Developer, hosted and enterprise, a workspace's owners and admins): the
 * sites the chat widget runs on, in the list shape, and a site opened in place (`?open=<id>`) with its cart-idle
 * pop-up and its callback handoff (saved with the section's one Save; their switches save at once), the callback
 * test, the catalog and order syncs and its Shopify store. The widget's key is made under API keys. A workspace
 * with one site opens it with no click; its way back still reaches the list (./site-address.ts).
 *
 * The edits of every site are kept by the section, so going back to the list or opening another site keeps them
 * unsaved, on the Save bar, and leaving the section with them asks first.
 */
import { useSearchParams } from 'next/navigation'

import { SectionFrame } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import type { SectionBodyProps } from '@/components/settings/shell/section-bodies'
import type { Site } from '@/lib/sites/types'
import { SITE_NOT_FOUND } from './copy'
import { OpenSiteMain, OpenSiteSide } from './open-site'
import { OPEN_SITE_PARAM, SITE_LIST_PARAM, openSiteOf } from './site-address'
import { SiteList } from './site-list'
import { useSiteEdits } from './use-site-edits'
import { useSitesRead } from './use-sites-read'
import { WIDGET_AREAS, WidgetDraftParts } from './widget-draft-parts'
import { WidgetKeyCard } from './widget-key-card'

const LOADING_CARDS: LoadingCards = { main: 1, side: 1 }

function SitesMain({ sites, missing }: { readonly sites: readonly Site[]; readonly missing: boolean }) {
  return (
    <>
      {missing && <p role="status" className="m-0 text-[13px] text-muted-foreground" data-testid="site-not-found">{SITE_NOT_FOUND}</p>}
      <SiteList sites={sites} />
    </>
  )
}

export function WidgetSection({ readOnly }: SectionBodyProps) {
  const { read, sites, saveSettings } = useSitesRead()
  const editing = useSiteEdits()
  const params = useSearchParams()
  const openId = params?.get(OPEN_SITE_PARAM) ?? null
  const open = openSiteOf(sites, openId, params?.has(SITE_LIST_PARAM) ?? false)
  const main = sites === undefined ? null : (
    <>
      {!readOnly && <WidgetDraftParts sites={sites} editing={editing} saveSettings={saveSettings} />}
      {open
        ? <OpenSiteMain site={open} editing={editing} saveSettings={saveSettings} readOnly={readOnly} />
        : <SitesMain sites={sites} missing={openId !== null} />}
    </>
  )
  const side = sites === undefined ? null : open
    ? <OpenSiteSide site={open} callbackUnsaved={open.id in editing.edits.callback} readOnly={readOnly} />
    : <WidgetKeyCard />
  return (
    <SectionFrame
      section="widget" areas={WIDGET_AREAS} readOnly={readOnly} read={read} loadingCards={LOADING_CARDS}
      main={main} side={side}
    />
  )
}
