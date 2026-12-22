'use client'

/**
 * PRD-300 (owner's decision of 13 Dec 2026) — "Add to a dashboard" on a tile in the chat. The tile joins a dashboard
 * as an UNSAVED change the person then saves: it is put in Data's draft store and the dashboard opens, editing on, with
 * the band "Draft. Nothing is saved yet." and Save. Nothing is ever saved here.
 *
 * - An existing dashboard: the tile is added (lib/dashboards/card-merge.ts) to the draft already held for that
 *   dashboard, else to its shown version (read fresh, `GET /api/dashboards/{id}`). A dashboard with no version shown,
 *   one that cannot be read, or a merge refused says why, and nothing is held. The draft keeps the version it was
 *   made from, so saving it never overwrites a version someone saved meanwhile.
 * - A new dashboard: the card's document as a new draft, with its title and the person's sentence, as the chat's draft
 *   card hands one over; saving it marks it made by Auto, since it comes with its chat.
 * - The store holds one draft. When a draft for another dashboard, or a new one, is waiting, the person is asked first;
 *   keeping it changes nothing.
 */
import { useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { useRouter } from 'next/navigation'

import { dashboardKeys, useDashboardsScope } from '@/hooks/use-dashboards'
import { apiClient } from '@/lib/api-client'
import { addCardTo, cardAsNewDraft } from '@/lib/dashboards/card-merge'
import { useDraftStore, useHeldDraft, type HeldDraft } from '@/lib/dashboards/draft-store'
import { DASHBOARD_NOT_READ, NO_VERSION_SHOWN } from '@/lib/dashboards/labels-chat-card'
import type { DashboardAnswer, DashboardDraft, DashboardListItem, PageMessage } from '@/lib/dashboards/types'
import type { TurnDashboardCard } from '@/types'

import { draftHref } from '../draft/held-elsewhere'

export type AddTarget =
  | { readonly kind: 'new' }
  | { readonly kind: 'existing'; readonly dashboard: DashboardListItem }

export interface AddCard {
  /** Adds the tile to `target`, or asks first when that would replace a draft waiting elsewhere. */
  readonly choose: (target: AddTarget) => void
  /** The target waiting on the question, or null. */
  readonly asking: AddTarget | null
  readonly confirm: () => void
  readonly cancel: () => void
  /** Why the tile was not added, or null. */
  readonly refused: string | null
  readonly busy: boolean
}

/** True when adding to `target` would replace the draft held: one for another dashboard, or a new one. */
export function replacesHeld(held: HeldDraft | null, target: AddTarget): boolean {
  if (held === null) return false
  return target.kind === 'new' || held.draft.dashboard_id !== target.dashboard.id
}

/** The change to hold for an existing dashboard: the tile added to `base`, under the held draft's words or the dashboard's. */
function changeOf(card: TurnDashboardCard, dashboard: DashboardListItem, base: PageMessage, held: HeldDraft | null): DashboardDraft | string {
  const merged = addCardTo(base, card.document)
  if (merged.refused !== null) return merged.refused
  const words = held?.draft.dashboard_id === dashboard.id ? held.draft : dashboard
  return { title: words.title, described_as: words.described_as, document: merged.message, dashboard_id: dashboard.id }
}

/** What the tile is added to: a document and the shown version it was made from (null when not known). */
interface Base {
  readonly document: PageMessage | null
  readonly version: string | null
}

/**
 * The draft held for that dashboard, with the version it was made from, else its shown version, read fresh. Saving
 * then names that version, so a version someone saves meanwhile is never overwritten (PRD-300 §5.13).
 */
async function baseOf(held: HeldDraft | null, id: string, read: (id: string) => Promise<DashboardAnswer>): Promise<Base> {
  if (held?.draft.dashboard_id === id) return { document: held.draft.document, version: held.baseVersion ?? null }
  const answer = await read(id)
  return { document: answer.document, version: answer.shown_version }
}

export function useAddCard(card: TurnDashboardCard, chatId: string): AddCard {
  const { ws } = useDashboardsScope()
  const held = useHeldDraft(ws)
  const hold = useDraftStore((state) => state.hold)
  const queryClient = useQueryClient()
  const router = useRouter()
  const [asking, setAsking] = useState<AddTarget | null>(null)
  const [refused, setRefused] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const put = (draft: DashboardDraft, baseVersion: string | null = null) => {
    if (ws === undefined) return
    hold({ workspaceId: ws, draft, chatId, ...(baseVersion !== null ? { baseVersion } : {}) })
    router.push(draftHref(draft.dashboard_id))
  }

  const read = (id: string) => queryClient.fetchQuery({ queryKey: dashboardKeys.one(ws, id), queryFn: () => apiClient.getDashboard(id) })

  const addToExisting = async (dashboard: DashboardListItem) => {
    setBusy(true)
    try {
      const base = await baseOf(held, dashboard.id, read)
      const change = base.document === null ? NO_VERSION_SHOWN : changeOf(card, dashboard, base.document, held)
      if (typeof change === 'string') setRefused(change)
      else put(change, base.version)
    } catch (error) {
      console.error('[dashboard card] the dashboard a chat tile was added to could not be read', error)
      setRefused(DASHBOARD_NOT_READ)
    } finally {
      setBusy(false)
    }
  }

  const addTo = (target: AddTarget) => {
    setRefused(null)
    if (target.kind === 'new') put(cardAsNewDraft(card))
    else void addToExisting(target.dashboard)
  }

  return {
    choose: (target) => (replacesHeld(held, target) ? setAsking(target) : addTo(target)),
    asking,
    confirm: () => {
      if (asking !== null) addTo(asking)
      setAsking(null)
    },
    cancel: () => setAsking(null),
    refused,
    busy,
  }
}
