'use client'

/**
 * PRD-293 US-409 — the unsaved edits of every site's two forms, kept by the section rather than by the open
 * site: going back to the list of sites, or opening another one, is a move inside the section (a query
 * parameter), so an edit made on one site stays unsaved, on the Save bar, until it is saved or discarded.
 * Only changed fields are kept; an edit put back to the saved value is no change.
 */
import { useCallback, useMemo, useState } from 'react'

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
  /** Forgets the edits of the given sites' form; every site's when no id is given. */
  clear(form: keyof SiteEdits, siteIds?: readonly string[]): void
}

const NO_EDITS: SiteEdits = { cartIdle: {}, callback: {} }

function withSite<T>(bySite: BySite<T>, siteId: string, value: T | null): BySite<T> {
  const others = Object.fromEntries(Object.entries(bySite).filter(([id]) => id !== siteId))
  return value === null ? others : { ...others, [siteId]: value }
}

function without<T>(bySite: BySite<T>, siteIds?: readonly string[]): BySite<T> {
  if (!siteIds) return {}
  return Object.fromEntries(Object.entries(bySite).filter(([id]) => !siteIds.includes(id)))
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
  const clear = useCallback((form: keyof SiteEdits, siteIds?: readonly string[]) => setEdits((previous) => (
    form === 'cartIdle'
      ? { ...previous, cartIdle: without(previous.cartIdle, siteIds) }
      : { ...previous, callback: without(previous.callback, siteIds) }
  )), [])
  return useMemo(() => ({ edits, editCartIdle, editCallback, clear }), [edits, editCartIdle, editCallback, clear])
}
