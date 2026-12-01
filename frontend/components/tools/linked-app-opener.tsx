'use client'

/**
 * PRD-286 Wave 2 — `/tools?app=<slug>` opens that app's details popup, once, for a connected app,
 * one agents need, or one in the catalogue. Old Marketplace links land here too (D1).
 *
 * The page's own lists are asked first, once the workspace's apps have loaded; an app not among
 * them is looked up in the catalogue by name. The server's search also matches descriptions and
 * puts the apps with most actions first, so a short name can match many apps: the lookup reads the
 * largest pages the route gives (1,000) and reads on until the exact name turns up or the results
 * end. A slug that names no app says so.
 */
import { useEffect, useRef } from 'react'
import { useSearchParams } from 'next/navigation'
import { toast } from 'sonner'

import { CATALOGUE_MAX_PAGE_SIZE, fetchCataloguePage } from '@/hooks/use-tools-api'
import type { CatalogueApp } from '@/lib/tools/app-types'
import { TOOLS_APP_PARAM, appSlug } from '@/lib/tools/links'
import { catalogueAppView, sameApp } from './app-view'
import type { AppView } from './app-view'
import { APP_NOT_FOUND, appNotFoundMessage } from './copy'

interface LinkedAppOpenerProps {
  /** Finds an app the page has loaded. */
  readonly find: (name: string) => AppView | undefined
  /** True once the workspace's apps have loaded, so a connected app is found among them. */
  readonly ready: boolean
  readonly open: (app: AppView) => void
}

/** The search results for `slug` from `offset` on, page by page, until its exact name is found. */
async function findFrom(slug: string, offset: number): Promise<CatalogueApp | null> {
  const page = await fetchCataloguePage({ search: slug, category: null }, offset, CATALOGUE_MAX_PAGE_SIZE)
  const match = page.apps.find((app) => sameApp(app.app_name, slug))
  if (match) return match
  const next = offset + page.apps.length
  const more = page.apps.length === CATALOGUE_MAX_PAGE_SIZE && next < page.total_apps
  return more ? findFrom(slug, next) : null
}

/** The catalogue's entry for `slug`, matched on the whole name, or null. */
export async function lookupCatalogueApp(slug: string): Promise<AppView | null> {
  const match = await findFrom(slug, 0)
  return match ? catalogueAppView(match) : null
}

function reportMissing(slug: string) {
  toast(APP_NOT_FOUND, { description: appNotFoundMessage(slug) })
}

export function LinkedAppOpener({ find, ready, open }: LinkedAppOpenerProps) {
  const params = useSearchParams()
  const slug = appSlug(params?.get(TOOLS_APP_PARAM) ?? '')
  const handled = useRef<string | null>(null)
  const mounted = useRef(true)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  useEffect(() => {
    if (!slug || !ready || handled.current === slug) return
    handled.current = slug
    const known = find(slug)
    if (known) return open(known)
    lookupCatalogueApp(slug).then(
      (app) => {
        if (!mounted.current) return
        if (app) open(app)
        else reportMissing(slug)
      },
      () => mounted.current && reportMissing(slug),
    )
  }, [slug, ready, find, open])

  return null
}
