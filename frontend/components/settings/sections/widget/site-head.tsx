'use client'

/**
 * PRD-293 US-409 — the head of a site opened in place: the way back to the list, the site's name, its type and
 * domain, and its state in words.
 */
import Link from 'next/link'
import { ArrowLeft } from 'lucide-react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { SECTION_HEADING } from '@/components/shared/page/page-parts'
import { cn } from '@/lib/utils'
import type { Site } from '@/lib/sites/types'
import { BACK_TO_SITES } from './copy'
import { SITE_LIST_HREF } from './site-address'
import { siteLine } from './site-list'
import { SiteState } from './site-state'

function BackToSites() {
  return (
    <Link href={SITE_LIST_HREF} className={cn('inline-flex w-fit items-center gap-1.5 rounded-sm text-[13px] font-medium text-foreground no-underline hover:text-muted-foreground', FOCUS_RING)}>
      <ArrowLeft className="h-[15px] w-[15px] shrink-0" aria-hidden="true" />
      {BACK_TO_SITES}
    </Link>
  )
}

export function SiteHead({ site }: { readonly site: Site }) {
  return (
    <div className="flex flex-col gap-3" data-testid="site-head">
      <BackToSites />
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex min-w-0 flex-col gap-1">
          <h2 className={cn('m-0', SECTION_HEADING)}>{site.display_name}</h2>
          <p className="m-0 text-[13px] text-muted-foreground">{siteLine(site)}</p>
        </div>
        <SiteState status={site.status} />
      </div>
    </div>
  )
}
