'use client'

/**
 * PRD-315 — the monthly media cap on Settings → Socials: its read, what was typed over it, and its save, one part
 * of the section's Save. The routes are `GET` and `PUT /api/socials/media-tools`, the ones the Brand kit's AI tools
 * use, under the same key, so the two pages show one amount. The save sends the monthly cap alone and leaves the
 * per-post cap and the default tools as they are.
 *
 * The routes answer only while Socials is on for the workspace. The card keeps this draft, not the row, so an
 * amount typed before Socials was turned off is neither lost nor left without a question: it stays unsaved, with
 * Save off and why, until Socials is on again or it is discarded.
 */
import { useCallback, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { mediaToolsKey, useSocialMediaTools } from '@/hooks/use-media-tools'
import { useSocialsOn } from '@/hooks/use-socials-api'
import { apiClient } from '@/lib/api-client'
import type { SocialMediaToolsResponse } from '@/lib/brand-style-types'
import { MEDIA_CAP_LABEL, NOT_A_CAP, SOCIALS_AREA_ID, TURN_ON_TO_SAVE } from './copy'
import { NOTHING_READ, mediaCapForm } from './media-cap'

/** The cap's save: rejects when the server refused it. */
function useSaveMediaCap(): (monthlyUsd: number) => Promise<void> {
  const { workspaceId } = useSocialsOn()
  const client = useQueryClient()
  return useCallback(async (monthlyUsd: number) => {
    const answer = await apiClient.updateSocialMediaTools({ monthly_cap_usd: monthlyUsd })
    const queryKey = mediaToolsKey(workspaceId)
    // A read that set out before the save would put the old amount back.
    await client.cancelQueries({ queryKey })
    client.setQueryData(queryKey, answer)
  }, [client, workspaceId])
}

export interface MediaCapDraft {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly tools: SocialMediaToolsResponse | undefined
  /** What the box holds. */
  readonly text: string
  /** What was typed is not an amount the cap can be. */
  readonly wrong: boolean
  type(text: string): void
}

export interface MediaCapDraftOptions {
  /** Socials is on for the workspace. */
  readonly enabled: boolean
  readonly readOnly: boolean
}

export function useMediaCapDraft({ enabled, readOnly }: MediaCapDraftOptions): MediaCapDraft {
  const query = useSocialMediaTools()
  const send = useSaveMediaCap()
  const [typed, setTyped] = useState<string | null>(null)
  const form = query.data ? mediaCapForm(query.data.caps, typed) : NOTHING_READ
  const wrong = form.dirty && form.amount === undefined
  const whyNot = wrong ? NOT_A_CAP : null
  const save = async () => {
    if (form.amount === undefined) return
    await send(form.amount)
    // What was typed while the save was out stays, unsaved.
    setTyped((now) => (now === typed ? null : now))
  }
  useDraftPart({
    id: SOCIALS_AREA_ID, area: SOCIALS_AREA_ID, label: MEDIA_CAP_LABEL, dirty: form.dirty && !readOnly,
    blocked: enabled ? whyNot : TURN_ON_TO_SAVE, save, discard: () => setTyped(null),
  })
  return { read: sectionReadOf([query]), tools: query.data, text: form.text, wrong, type: setTyped }
}
