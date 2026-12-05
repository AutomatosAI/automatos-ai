'use client'

/**
 * PRD-293 US-409 — the workspace's sites in the list shape: one row per site with its kind, its name (which opens
 * it in place, `?open=<id>`), its type and domain, its state in words, and Open. With no site, the card says how
 * the first one appears. Opening a site is reading it, so a reader opens one too.
 */
import Link from 'next/link'
import { Code2, Globe, ShoppingBag } from 'lucide-react'

import { OUTLINE_BUTTON, FOCUS_RING } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { cn } from '@/lib/utils'
import type { Site, SiteType } from '@/lib/sites/types'
import { NO_SITES, NO_SITES_NEXT, OPEN, SITES_LINE, SITES_TITLE, TYPE_LABEL } from './copy'
import { SiteState } from './site-state'
import { siteHref } from './site-address'

const TYPE_ICON: Readonly<Record<SiteType, typeof Globe>> = {
  shopify: ShoppingBag,
  wix: Globe,
  woocommerce: ShoppingBag,
  custom: Code2,
}

/** "Shopify · store.myshopify.com", or the type alone. */
export function siteLine(site: Site): string {
  const type = TYPE_LABEL[site.type] ?? site.type
  return site.external_id ? `${type} · ${site.external_id}` : type
}

function SiteRow({ site }: { readonly site: Site }) {
  const Icon = TYPE_ICON[site.type] ?? Globe
  const href = siteHref(site.id)
  return (
    <div className="flex min-h-[68px] flex-wrap items-center gap-3.5 py-2" data-testid={`site-row-${site.id}`}>
      <span aria-hidden="true" className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-muted/60 text-foreground">
        <Icon className="h-4 w-4" />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <Link href={href} className={cn('w-fit rounded-sm text-sm font-medium text-foreground no-underline hover:text-muted-foreground', FOCUS_RING)}>
          {site.display_name}
        </Link>
        <span className="text-[12.5px] text-muted-foreground">{siteLine(site)}</span>
      </div>
      <SiteState status={site.status} />
      <Link href={href} aria-label={`${OPEN} ${site.display_name}`}
        className={cn('inline-flex items-center justify-center border font-medium text-foreground', OUTLINE_BUTTON, FOCUS_RING)}>
        {OPEN}
      </Link>
    </div>
  )
}

export function SiteList({ sites }: { readonly sites: readonly Site[] }) {
  return (
    <SettingsCard alwaysOpen title={SITES_TITLE} description={SITES_LINE} testId="widget-sites">
      {sites.length === 0 ? (
        <div className="flex flex-col gap-1 py-4" data-testid="widget-no-sites">
          <p className="m-0 text-sm text-foreground">{NO_SITES}</p>
          <p className="m-0 text-[12.5px] text-muted-foreground">{NO_SITES_NEXT}</p>
        </div>
      ) : (
        sites.map((site) => <SiteRow key={site.id} site={site} />)
      )}
    </SettingsCard>
  )
}
