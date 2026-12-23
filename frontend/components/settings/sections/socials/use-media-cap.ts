'use client'

/**
 * PRD-315 — the monthly media cap's read and save on Settings → Socials: `GET` and `PUT /api/socials/media-tools`,
 * the ones the Brand kit's AI tools use, under the same key, so the two pages show one amount. The save sends the
 * monthly cap alone and leaves the per-post cap and the default tools as they are. The route answers only while
 * Socials is on for the workspace, so nothing is asked for before then.
 */
import { useCallback } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { mediaToolsKey, useSocialMediaTools } from '@/hooks/use-media-tools'
import { useSocialsOn } from '@/hooks/use-socials-api'
import { apiClient } from '@/lib/api-client'
import type { SocialMediaToolsResponse } from '@/lib/brand-style-types'

export interface MediaCap {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly tools: SocialMediaToolsResponse | undefined
  /** Saves the monthly cap; rejects when the server refused it. */
  save(monthlyUsd: number): Promise<void>
}

export function useMediaCap(): MediaCap {
  const { workspaceId } = useSocialsOn()
  const client = useQueryClient()
  const query = useSocialMediaTools()
  const save = useCallback(async (monthlyUsd: number) => {
    const answer = await apiClient.updateSocialMediaTools({ monthly_cap_usd: monthlyUsd })
    client.setQueryData(mediaToolsKey(workspaceId), answer)
  }, [client, workspaceId])
  return { read: sectionReadOf([query]), tools: query.data, save }
}
