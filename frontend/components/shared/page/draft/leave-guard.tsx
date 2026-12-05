'use client'

/**
 * PRD-291 §4.5 — leaving with unsaved changes asks once: Save, Discard or Stay.
 *
 * Next's app router has no way to block a route change, so the guard covers each way out on its own, and
 * only while something is unsaved:
 * - `navigate(href)`, for a move made from code (the list's switcher, a button);
 * - one capture-phase click listener on the document, for every in-app link (the agent list, the app's
 *   sidebar, a link in a tab): it runs before React's handlers, so a stopped click never reaches Next's Link;
 * - one capture-phase `popstate` listener, for the browser's Back and Forward: it runs before Next's own,
 *   puts this agent's entry back and asks; Save or Discard then goes back for real;
 * - `beforeunload`, for closing or reloading the browser tab (the browser asks in its own words).
 * Which move asks is `asksBeforeLeaving` (leave-decision.ts): moving between this agent's tabs never does.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import type { MutableRefObject, ReactNode } from 'react'
import { usePathname, useRouter } from 'next/navigation'

import { AGENT_TAB_LABELS } from '../agent-page-copy'
import { useDraft } from './draft-registry'
import { asksBeforeLeaving, opensInPlace } from './leave-decision'
import { LeaveDialog } from './leave-dialog'

type Pending = { readonly kind: 'push'; readonly href: string } | { readonly kind: 'back' }
type Asks = (href: string) => boolean
type OnAsk = (pending: Pending) => void

interface LeaveGuardValue {
  navigate(href: string): void
}

const LeaveGuardContext = createContext<LeaveGuardValue | null>(null)

/** A same-origin URL as the router takes it: path, query and hash. */
function inAppHref(url: URL): string {
  return `${url.pathname}${url.search}${url.hash}`
}

function useLinkGuard(dirty: boolean, asks: Asks, onAsk: OnAsk): void {
  useEffect(() => {
    if (!dirty) return undefined
    const onClick = (event: MouseEvent) => {
      const anchor = (event.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null
      if (!anchor || event.defaultPrevented) return
      const click = {
        button: event.button, metaKey: event.metaKey, ctrlKey: event.ctrlKey, shiftKey: event.shiftKey,
        altKey: event.altKey, target: anchor.target, download: anchor.hasAttribute('download'),
      }
      if (!opensInPlace(click) || !asks(anchor.href)) return
      event.preventDefault()
      event.stopPropagation()
      onAsk({ kind: 'push', href: inAppHref(new URL(anchor.href)) })
    }
    document.addEventListener('click', onClick, true)
    return () => document.removeEventListener('click', onClick, true)
  }, [dirty, asks, onAsk])
}

function useBackGuard(dirty: boolean, asks: Asks, onAsk: OnAsk, leaving: MutableRefObject<boolean>): void {
  const pathname = usePathname()
  const here = useRef<{ state: unknown; url: string } | null>(null)
  useEffect(() => {
    here.current = { state: window.history.state, url: window.location.href }
  }, [pathname])
  useEffect(() => {
    if (!dirty) return undefined
    const onPop = (event: PopStateEvent) => {
      if (leaving.current) { leaving.current = false; return }
      const back = here.current
      if (!back || !asks(`${window.location.pathname}${window.location.search}`)) return
      event.stopImmediatePropagation()
      window.history.pushState(back.state, '', back.url)
      onAsk({ kind: 'back' })
    }
    window.addEventListener('popstate', onPop, true)
    return () => window.removeEventListener('popstate', onPop, true)
  }, [dirty, asks, onAsk, leaving])
}

/**
 * Goes back for real after Save or Discard. `leaving` lets that one popstate through the guard; the
 * once-only listener clears it on that same popstate even when the guard's listener is already gone (the
 * page went clean first), so the flag can never wait, set, for a later Back that should ask.
 */
function goBackOnce(leaving: MutableRefObject<boolean>): void {
  leaving.current = true
  window.addEventListener('popstate', () => { leaving.current = false }, { once: true })
  window.history.back()
}

function useUnloadGuard(dirty: boolean): void {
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

export interface LeaveGuardProps {
  /** The open agent's name, for the question; '' on the New agent form. */
  readonly agentName: string
  readonly children: ReactNode
}

export function LeaveGuard({ agentName, children }: LeaveGuardProps) {
  const router = useRouter()
  const pathname = usePathname() ?? ''
  const draft = useDraft()
  const [pending, setPending] = useState<Pending | null>(null)
  const leaving = useRef(false)
  const asks = useCallback<Asks>((href) => asksBeforeLeaving({
    dirty: draft.dirty, fromPath: pathname, toHref: href, origin: window.location.origin,
  }), [draft.dirty, pathname])
  const navigate = useCallback((href: string) => {
    if (asks(href)) setPending({ kind: 'push', href })
    else router.push(href)
  }, [asks, router])
  useLinkGuard(draft.dirty, asks, setPending)
  useBackGuard(draft.dirty, asks, setPending, leaving)
  useUnloadGuard(draft.dirty)

  const proceed = (move: Pending) => {
    if (move.kind === 'push') { router.push(move.href); return }
    goBackOnce(leaving)
  }
  const decide = async (choice: 'save' | 'discard') => {
    const move = pending
    if (choice === 'save' && !(await draft.saveAll())) { setPending(null); return }
    if (choice === 'discard') draft.discardAll()
    setPending(null)
    if (move) proceed(move)
  }

  const value = useMemo<LeaveGuardValue>(() => ({ navigate }), [navigate])

  return (
    <LeaveGuardContext.Provider value={value}>
      {children}
      <LeaveDialog
        open={pending !== null}
        agentName={agentName}
        tabs={draft.dirtyTabs.map((tab) => AGENT_TAB_LABELS[tab])}
        saving={draft.saving}
        onSave={() => { void decide('save') }}
        onDiscard={() => { void decide('discard') }}
        onStay={() => setPending(null)}
      />
    </LeaveGuardContext.Provider>
  )
}

/** The guarded navigation: asks first when the move leaves this agent with unsaved changes. */
export function useLeaveNavigate(): (href: string) => void {
  const guard = useContext(LeaveGuardContext)
  if (!guard) throw new Error('useLeaveNavigate must be used inside the agent page (LeaveGuard)')
  return guard.navigate
}
