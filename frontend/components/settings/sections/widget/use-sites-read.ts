'use client'

/**
 * PRD-293 US-409 — what Settings → Widget reads and saves: the workspace's sites (`GET /api/sites`) and a site's
 * settings (`PATCH /api/sites/{id}/settings`, which answers the site as stored). A save puts the answered site
 * in the read, so every card shows what the server now holds.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { listSites, updateSiteSettings } from '@/lib/sites/api'
import type { Site, SiteSettings } from '@/lib/sites/types'
import { FAILED_DETAIL } from './copy'

const SITES_READ_KEY = ['settings', 'widget', 'sites'] as const

export interface SitesRead {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly sites: readonly Site[] | undefined
  /** Saves one top-level key of a site's settings; rejects when the server refused it. */
  saveSettings(siteId: string, patch: Partial<SiteSettings>): Promise<void>
}

export function useSitesRead(): SitesRead {
  const client = useQueryClient()
  const sites = useQuery({ queryKey: SITES_READ_KEY, queryFn: listSites, refetchOnWindowFocus: false })
  const saveSettings = useCallback(async (siteId: string, patch: Partial<SiteSettings>) => {
    const updated = await updateSiteSettings(siteId, patch)
    client.setQueryData<Site[]>(SITES_READ_KEY, (previous) =>
      previous?.map((site) => (site.id === updated.id ? updated : site)))
  }, [client])
  return { read: sectionReadOf([sites], FAILED_DETAIL), sites: sites.data, saveSettings }
}
