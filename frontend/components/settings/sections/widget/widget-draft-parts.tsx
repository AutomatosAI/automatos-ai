'use client'

/**
 * PRD-293 US-409 — the section's two parts of the draft: every site's unsaved cart-idle fields, and every site's
 * unsaved callback destination. Save checks each edit first (a problem refuses the whole part, with the reason,
 * and nothing is sent), then sends each site its own key, as read with the changed fields set. A site that saved
 * loses its edits; one the server refused keeps them, and the bar says why.
 */
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { Site } from '@/lib/sites/types'
import { CALLBACK_AREA, CART_IDLE_AREA, GREETING_PROBLEM, WEBHOOK_PROBLEM, idleProblem } from './copy'
import { IDLE_MAX, IDLE_MIN, callbackOf, cartIdleToSave, greetingGiven, idleInRange, webhookGiven } from './site-model'
import type { SiteEditing } from './use-site-edits'
import type { SitesRead } from './use-sites-read'

const CART_IDLE_ID = 'cart-idle'
const CALLBACK_ID = 'callback'

/** The section's areas: the cart-idle and the callback forms, which take part in Save. */
export const WIDGET_AREAS: readonly DraftArea[] = [
  { id: CART_IDLE_ID, label: CART_IDLE_AREA },
  { id: CALLBACK_ID, label: CALLBACK_AREA },
]

interface SaveEach<T> {
  readonly pending: Readonly<Record<string, T>>
  readonly sites: readonly Site[]
  /** Why this edit cannot be sent, or null. */
  readonly problem: (site: Site, value: T) => string | null
  readonly send: (site: Site, value: T) => Promise<void>
  readonly done: (siteIds: readonly string[]) => void
}

async function saveEach<T>({ pending, sites, problem, send, done }: SaveEach<T>): Promise<void> {
  const known = sites.filter((site) => site.id in pending)
  const gone = Object.keys(pending).filter((id) => !known.some((site) => site.id === id))
  if (gone.length > 0) done(gone)
  for (const site of known) {
    const why = problem(site, pending[site.id])
    if (why) throw new DraftRefusal(`${site.display_name}: ${why}`)
  }
  for (const site of known) {
    await send(site, pending[site.id])
    done([site.id])
  }
}

export interface WidgetDraftPartsProps {
  readonly sites: readonly Site[]
  readonly editing: SiteEditing
  readonly saveSettings: SitesRead['saveSettings']
}

/** Registers the two parts; draws nothing. */
export function WidgetDraftParts({ sites, editing, saveSettings }: WidgetDraftPartsProps) {
  const { edits, clear } = editing
  useDraftPart({
    id: CART_IDLE_ID, area: CART_IDLE_ID, label: CART_IDLE_AREA, dirty: Object.keys(edits.cartIdle).length > 0,
    save: () => saveEach({
      pending: edits.cartIdle, sites, done: (ids) => clear('cartIdle', ids),
      problem: (site, value) => {
        const next = cartIdleToSave(site, value)
        if (!idleInRange(next.idle_seconds)) return idleProblem(IDLE_MIN, IDLE_MAX)
        return greetingGiven(next.greeting) ? null : GREETING_PROBLEM
      },
      send: (site, value) => saveSettings(site.id, { cart_idle: cartIdleToSave(site, value) }),
    }),
    discard: () => clear('cartIdle'),
  })
  useDraftPart({
    id: CALLBACK_ID, area: CALLBACK_ID, label: CALLBACK_AREA, dirty: Object.keys(edits.callback).length > 0,
    save: () => saveEach({
      pending: edits.callback, sites, done: (ids) => clear('callback', ids),
      problem: (_site, value) => (webhookGiven(value) ? null : WEBHOOK_PROBLEM),
      send: (site, value) => saveSettings(site.id, {
        callback: { enabled: callbackOf(site).enabled, destinations: [...value] },
      }),
    }),
    discard: () => clear('callback'),
  })
  return null
}
