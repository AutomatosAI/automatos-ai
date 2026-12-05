'use client'

/**
 * PRD-293 US-409 — a Shopify site's store, in the side column: its domain, links to its theme editor and its
 * Shopify admin (each opens in a new tab), and what the site can do, each capability in words.
 */
import { ExternalLink } from 'lucide-react'

import { FOCUS_RING, OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { cn } from '@/lib/utils'
import type { Site } from '@/lib/sites/types'
import {
  CAPABILITIES, CAPABILITY_LABEL, NO, OPEN_SHOPIFY_ADMIN, OPEN_THEME_EDITOR, STORE_DOMAIN, STORE_TITLE, YES,
} from './copy'

const LINK_CLASS = cn('inline-flex items-center gap-1 border font-medium text-foreground no-underline', OUTLINE_BUTTON, FOCUS_RING)

function StoreLinks({ domain }: { readonly domain: string }) {
  return (
    <>
      <div className="flex items-center justify-between gap-2 text-[12.5px]">
        <span className="text-muted-foreground">{STORE_DOMAIN}</span>
        <code className="rounded bg-secondary px-2 py-1 font-mono text-xs text-foreground">{domain}</code>
      </div>
      <div className="flex flex-wrap gap-2">
        <a href={`https://${domain}/admin/themes/current/editor`} target="_blank" rel="noopener noreferrer" className={LINK_CLASS}>
          {OPEN_THEME_EDITOR} <ExternalLink className="h-3 w-3" aria-hidden="true" />
        </a>
        <a href={`https://${domain}/admin`} target="_blank" rel="noopener noreferrer" className={LINK_CLASS}>
          {OPEN_SHOPIFY_ADMIN} <ExternalLink className="h-3 w-3" aria-hidden="true" />
        </a>
      </div>
    </>
  )
}

export function ShopifyStoreCard({ site }: { readonly site: Site }) {
  return (
    <SideCard title={STORE_TITLE} testId="shopify-store">
      {site.external_id && <StoreLinks domain={site.external_id} />}
      <span className="text-[12.5px] font-medium text-foreground">{CAPABILITIES}</span>
      <dl className="m-0 grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 text-xs" data-testid="shopify-capabilities">
        {Object.entries(site.capabilities).map(([key, value]) => (
          <div key={key} className="contents">
            <dt className="text-muted-foreground">{CAPABILITY_LABEL[key] ?? key}</dt>
            <dd className="m-0 text-foreground">{value ? YES : NO}</dd>
          </div>
        ))}
      </dl>
    </SideCard>
  )
}
