'use client'

/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — leaving a page with unsaved changes asks once: Save, Discard or
 * Stay.
 *
 * Next's app router has no way to block a route change, so each way out is covered on its own, and only while
 * something is unsaved (./leave-listeners.ts): a move made from code (`useLeaveNavigate`), every in-app link, the
 * browser's Back and Forward, and closing or reloading the tab. Which move asks is `asksBeforeLeaving`
 * (leave-decision.ts) with the page's own `samePage` rule, and its `pageKey` where the page shows another thing on
 * the same path: a move the rules call the same page never does. The page names the thing being edited and may
 * word the question.
 *
 * The guard hands its draft to the page's one `LeaveScope` (./leave-scope.tsx), which asks one question for every
 * draft on the page; a guard with no scope above it makes its own.
 */
import { useEffect, useId, useRef } from 'react'
import type { ReactNode } from 'react'
import { usePathname } from 'next/navigation'

import { useDraft } from './draft-registry'
import { asksBeforeLeaving } from './leave-decision'
import type { PageKeyRule, SamePageRule } from './leave-decision'
import { DEFAULT_LEAVE_WORDING, LeaveScope, useLeaveScope } from './leave-scope'
import type { LeaveScopeValue, LeaveWording } from './leave-scope'

export { DEFAULT_LEAVE_WORDING } from './leave-scope'
export type { LeaveWording } from './leave-scope'

export interface LeaveGuardProps {
  /** The thing being edited (the open agent, the section), named in the question; '' when it has none. */
  readonly name: string
  /** The page's "same page, do not ask" rule: a move it accepts never asks. */
  readonly samePage: SamePageRule
  /** What the page shows on its path, where its query opens another thing in place (`leave-decision.ts`). */
  readonly pageKey?: PageKeyRule
  /** The question's words; the shared ones ("Leave with unsaved changes?") where left out. */
  readonly wording?: Partial<LeaveWording>
  /** The question's test id; `leave-dialog` by default. */
  readonly dialogTestId?: string
  readonly children: ReactNode
}

type MemberProps = Omit<LeaveGuardProps, 'children'> & { readonly scope: LeaveScopeValue }

/** Hands the page's draft and rules to the scope while mounted. */
function GuardMember({ scope, name, samePage, pageKey, wording, dialogTestId }: MemberProps) {
  const draft = useDraft()
  const drawn = useRef(draft)
  drawn.current = draft
  const pathname = usePathname() ?? ''
  const id = useId()
  const title = wording?.title ?? DEFAULT_LEAVE_WORDING.title
  const question = wording?.question ?? DEFAULT_LEAVE_WORDING.question
  useEffect(() => {
    scope.upsert(id, {
      name, dialogTestId, draft, current: () => drawn.current, words: { title, question },
      leaves: (toHref, fromHref) => asksBeforeLeaving({
        dirty: true, fromPath: pathname, toHref, origin: window.location.origin, samePage, fromHref, pageKey,
      }),
    })
  }, [scope, id, name, dialogTestId, draft, title, question, pathname, samePage, pageKey])
  useEffect(() => () => scope.remove(id), [scope, id])
  return null
}

function ScopedGuard({ children, ...rules }: LeaveGuardProps) {
  const scope = useLeaveScope()
  if (!scope) return null
  return (
    <>
      <GuardMember scope={scope} {...rules} />
      {children}
    </>
  )
}

export function LeaveGuard(props: LeaveGuardProps) {
  const outer = useLeaveScope()
  if (outer) return <ScopedGuard {...props} />
  return (
    <LeaveScope>
      <ScopedGuard {...props} />
    </LeaveScope>
  )
}

/** The guarded navigation: asks first when the move leaves this page with unsaved changes. */
export function useLeaveNavigate(): (href: string) => void {
  const scope = useLeaveScope()
  if (!scope) throw new Error('useLeaveNavigate must be used inside a LeaveGuard')
  return scope.navigate
}
