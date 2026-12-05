'use client'

/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — the ways out of a page that the leave question covers, each watched only
 * while something is unsaved (./leave-scope.tsx installs them once for the page):
 * - one capture-phase click listener on the document, for every in-app link (a page's list, the app's sidebar, a
 *   link in the body): it runs before React's handlers, so a stopped click never reaches Next's Link;
 * - one capture-phase `popstate` listener, for the browser's Back and Forward: it runs before Next's own, puts this
 *   page's entry back and asks; Save or Discard then goes back for real (`goBackOnce`);
 * - `beforeunload`, for closing or reloading the browser tab (the browser asks in its own words).
 * A move made from code goes through the scope's `navigate`.
 */
import { useEffect, useRef } from 'react'
import type { MutableRefObject } from 'react'
import { usePathname } from 'next/navigation'

import { opensInPlace } from './leave-decision'

export type Pending = { readonly kind: 'push'; readonly href: string } | { readonly kind: 'back' }
/** Whether a move to `toHref` from the address `fromHref` (path, query and hash) asks first. */
export type Asks = (toHref: string, fromHref: string) => boolean
export type OnAsk = (pending: Pending) => void

/** A same-origin URL as the router takes it: path, query and hash. */
function inAppHref(url: URL): string {
  return `${url.pathname}${url.search}${url.hash}`
}

export function useLinkGuard(dirty: boolean, asks: Asks, onAsk: OnAsk): void {
  useEffect(() => {
    if (!dirty) return undefined
    const onClick = (event: MouseEvent) => {
      const anchor = (event.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null
      if (!anchor || event.defaultPrevented) return
      const click = {
        button: event.button, metaKey: event.metaKey, ctrlKey: event.ctrlKey, shiftKey: event.shiftKey,
        altKey: event.altKey, target: anchor.target, download: anchor.hasAttribute('download'),
      }
      if (!opensInPlace(click) || !asks(anchor.href, window.location.href)) return
      event.preventDefault()
      event.stopPropagation()
      onAsk({ kind: 'push', href: inAppHref(new URL(anchor.href)) })
    }
    document.addEventListener('click', onClick, true)
    return () => document.removeEventListener('click', onClick, true)
  }, [dirty, asks, onAsk])
}

/**
 * The address the page was on before a Back, read after every render of the scope, query included. The path is
 * watched here, so every move by path renders the scope again. A move that changes only the query renders it again
 * only through the page: a page that opens a thing by its query (`pageKey`) reads its search params above the scope
 * (Settings' page and its Prompts section both do), so its scope is drawn again on each such move. Search params are
 * not read here, so a page that never reads them needs no Suspense boundary for this guard.
 */
function useCurrentEntry(): MutableRefObject<{ state: unknown; url: string } | null> {
  usePathname()
  const here = useRef<{ state: unknown; url: string } | null>(null)
  useEffect(() => {
    here.current = { state: window.history.state, url: window.location.href }
  })
  return here
}

export function useBackGuard(dirty: boolean, asks: Asks, onAsk: OnAsk, leaving: MutableRefObject<boolean>): void {
  const here = useCurrentEntry()
  useEffect(() => {
    if (!dirty) return undefined
    const onPop = (event: PopStateEvent) => {
      if (leaving.current) { leaving.current = false; return }
      const back = here.current
      if (!back || !asks(`${window.location.pathname}${window.location.search}`, back.url)) return
      event.stopImmediatePropagation()
      window.history.pushState(back.state, '', back.url)
      onAsk({ kind: 'back' })
    }
    window.addEventListener('popstate', onPop, true)
    return () => window.removeEventListener('popstate', onPop, true)
  }, [dirty, asks, onAsk, leaving, here])
}

/**
 * Goes back for real after Save or Discard. `leaving` lets that one popstate through the guard; the
 * once-only listener clears it on that same popstate even when the guard's listener is already gone (the
 * page went clean first), so the flag can never wait, set, for a later Back that should ask.
 */
export function goBackOnce(leaving: MutableRefObject<boolean>): void {
  leaving.current = true
  window.addEventListener('popstate', () => { leaving.current = false }, { once: true })
  window.history.back()
}

export function useUnloadGuard(dirty: boolean): void {
  useEffect(() => {
    if (!dirty) return undefined
    const onUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      event.returnValue = ''
    }
    window.addEventListener('beforeunload', onUnload)
    return () => window.removeEventListener('beforeunload', onUnload)
  }, [dirty])
}
