'use client'

/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — leaving a page with unsaved changes asks once: Save, Discard or
 * Stay.
 *
 * Next's app router has no way to block a route change, so the guard covers each way out on its own, and
 * only while something is unsaved:
 * - `navigate(href)`, for a move made from code (a list's switcher, a button);
 * - one capture-phase click listener on the document, for every in-app link (a page's list, the app's
 *   sidebar, a link in the body): it runs before React's handlers, so a stopped click never reaches Next's Link;
 * - one capture-phase `popstate` listener, for the browser's Back and Forward: it runs before Next's own,
 *   puts this page's entry back and asks; Save or Discard then goes back for real;
 * - `beforeunload`, for closing or reloading the browser tab (the browser asks in its own words).
 * Which move asks is `asksBeforeLeaving` (leave-decision.ts) with the page's own `samePage` rule: a move the
 * rule calls the same page never does. The page names the thing being edited and may word the question.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import type { MutableRefObject, ReactNode } from 'react'
import { usePathname, useRouter } from 'next/navigation'

import { LEAVE_TITLE, THIS_PAGE, unsavedQuestion } from '../page-copy'
import { useDraft } from './draft-registry'
import { asksBeforeLeaving, opensInPlace } from './leave-decision'
import type { SamePageRule } from './leave-decision'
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

/** How the question is worded, from the thing's name and the labels of the areas with unsaved changes. */
export interface LeaveWording {
  title(name: string): string
  question(name: string, labels: readonly string[]): string
}

export const DEFAULT_LEAVE_WORDING: LeaveWording = {
  title: () => LEAVE_TITLE,
  question: (name, labels) => unsavedQuestion(name || THIS_PAGE, labels),
}

export interface LeaveGuardProps {
  /** The thing being edited (the open agent, the section), named in the question; '' when it has none. */
  readonly name: string
  /** The page's "same page, do not ask" rule: a move it accepts never asks. */
  readonly samePage: SamePageRule
  /** The question's words; the shared ones ("Leave with unsaved changes?") where left out. */
  readonly wording?: Partial<LeaveWording>
  /** The question's test id; `leave-dialog` by default. */
  readonly dialogTestId?: string
  readonly children: ReactNode
}

export function LeaveGuard({ name, samePage, wording, dialogTestId, children }: LeaveGuardProps) {
  const router = useRouter()
  const pathname = usePathname() ?? ''
  const draft = useDraft()
  const [pending, setPending] = useState<Pending | null>(null)
  const leaving = useRef(false)
  const words = { ...DEFAULT_LEAVE_WORDING, ...wording }
  const asks = useCallback<Asks>((href) => asksBeforeLeaving({
    dirty: draft.dirty, fromPath: pathname, toHref: href, origin: window.location.origin, samePage,
  }), [draft.dirty, pathname, samePage])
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
        title={words.title(name)}
        question={words.question(name, draft.dirtyLabels)}
        testId={dialogTestId}
        saving={draft.saving}
        onSave={() => { void decide('save') }}
        onDiscard={() => { void decide('discard') }}
        onStay={() => setPending(null)}
      />
    </LeaveGuardContext.Provider>
  )
}

/** The guarded navigation: asks first when the move leaves this page with unsaved changes. */
export function useLeaveNavigate(): (href: string) => void {
  const guard = useContext(LeaveGuardContext)
  if (!guard) throw new Error('useLeaveNavigate must be used inside a LeaveGuard')
  return guard.navigate
}
