'use client'

/**
 * PRD-293 US-409 — the unsaved edits of every site's two forms, kept by the section rather than by the open
 * site: going back to the list of sites, or opening another one, is a move inside the section (a query
 * parameter), so an edit made on one site stays unsaved, on the Save bar, until it is saved or discarded.
 * Only changed fields are kept; an edit put back to the saved value is no change.
 */
import { useCallback, useMemo, useState } from 'react'

import { editsSinceSave } from '@/components/settings/parts/edits-since-save'
import type { CallbackDestination, Site } from '@/lib/sites/types'
import { callbackOf, sameDestinations, withCartIdleEdit } from './site-model'
import type { CartIdleEdits } from './site-model'

type BySite<T> = Readonly<Record<string, T>>

export interface SiteEdits {
  readonly cartIdle: BySite<CartIdleEdits>
  readonly callback: BySite<readonly CallbackDestination[]>
}

export interface SiteEditing {
  readonly edits: SiteEdits
  editCartIdle(site: Site, patch: CartIdleEdits): void
  editCallback(site: Site, destinations: readonly CallbackDestination[]): void
  /** Forgets every site's edits of the form (Discard). */
  clear(form: keyof SiteEdits): void
  /**
   * Forgets the edits of the form that a save sent, as they were sent (by site). An edit made to a site while its
   * save was out stays, and so stays unsaved.
   */
  clearSent(form: keyof SiteEdits, sent: Readonly<Record<string, unknown>>): void
}

const NO_EDITS: SiteEdits = { cartIdle: {}, callback: {} }

function withSite<T>(bySite: BySite<T>, siteId: string, value: T | null): BySite<T> {
  const others = Object.fromEntries(Object.entries(bySite).filter(([id]) => id !== siteId))
  return value === null ? others : { ...others, [siteId]: value }
}

export function useSiteEdits(): SiteEditing {
  const [edits, setEdits] = useState<SiteEdits>(NO_EDITS)
  const editCartIdle = useCallback((site: Site, patch: CartIdleEdits) => setEdits((previous) => {
    const next = withCartIdleEdit(site, previous.cartIdle[site.id] ?? {}, patch)
    return { ...previous, cartIdle: withSite(previous.cartIdle, site.id, Object.keys(next).length ? next : null) }
  }), [])
  const editCallback = useCallback((site: Site, destinations: readonly CallbackDestination[]) => setEdits((previous) => {
    const unchanged = sameDestinations(destinations, callbackOf(site).destinations)
    return { ...previous, callback: withSite(previous.callback, site.id, unchanged ? null : destinations) }
  }), [])
  const clear = useCallback((form: keyof SiteEdits) => setEdits((previous) => (
    form === 'cartIdle' ? { ...previous, cartIdle: {} } : { ...previous, callback: {} }
  )), [])
  const clearSent = useCallback((form: keyof SiteEdits, sent: Readonly<Record<string, unknown>>) => setEdits((previous) => (
    form === 'cartIdle'
      ? { ...previous, cartIdle: editsSinceSave(previous.cartIdle, sent as BySite<CartIdleEdits>) }
      : { ...previous, callback: editsSinceSave(previous.callback, sent as BySite<readonly CallbackDestination[]>) }
  )), [])
  return useMemo(
    () => ({ edits, editCartIdle, editCallback, clear, clearSent }),
    [edits, editCartIdle, editCallback, clear, clearSent],
  )
}
