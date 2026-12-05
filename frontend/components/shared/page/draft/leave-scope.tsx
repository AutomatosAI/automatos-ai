'use client'

/**
 * PRD-293 §4.5 — one leave question for a whole page, however many drafts it holds (a Settings section's body and
 * its Advanced card each have their own draft and Save bar).
 *
 * Every `LeaveGuard` inside a `LeaveScope` hands the scope its draft, its name and its "same page" rule, and asks
 * nothing on its own. The scope watches each way out once (./leave-listeners.ts) and asks when the move leaves the
 * page of any draft with unsaved changes. Its one question names every unsaved area, in the words of the first
 * draft that has some: Save saves every unsaved draft and leaves only when all of them saved, Discard puts every
 * one back, Stay keeps them all. A `LeaveGuard` with no scope above it makes its own (the agent page).
 */
import { createContext, useCallback, useContext, useMemo, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { useRouter } from 'next/navigation'

import { LEAVE_TITLE, THIS_PAGE, unsavedQuestion } from '../page-copy'
import type { DraftState } from './draft-registry'
import { LeaveDialog } from './leave-dialog'
import { goBackOnce, useBackGuard, useLinkGuard, useUnloadGuard } from './leave-listeners'
import type { Asks, Pending } from './leave-listeners'

/** How the question is worded, from the thing's name and the labels of the areas with unsaved changes. */
export interface LeaveWording {
  title(name: string): string
  question(name: string, labels: readonly string[]): string
}

export const DEFAULT_LEAVE_WORDING: LeaveWording = {
  title: () => LEAVE_TITLE,
  question: (name, labels) => unsavedQuestion(name || THIS_PAGE, labels),
}

/** One draft of the page, as its guard hands it to the scope. */
export interface LeaveMember {
  /** The thing being edited, named in the question; '' when it has none. */
  readonly name: string
  readonly words: LeaveWording
  readonly dialogTestId?: string
  readonly draft: DraftState
  /**
   * The draft as its page last drew it. A member reaches the scope one render after its page drew it, so a move a
   * page makes from code as its draft turns clean (after it created or deleted the thing it edits) is judged on
   * this one, not on `draft`.
   */
  current(): DraftState
  /** Whether a move to `toHref` from `fromHref` leaves this draft's page. */
  leaves(toHref: string, fromHref: string): boolean
}

export interface LeaveScopeValue {
  upsert(id: string, member: LeaveMember): void
  remove(id: string): void
  /** A move made from code: asks first when it leaves the page of an unsaved draft. */
  navigate(href: string): void
}

const LeaveScopeContext = createContext<LeaveScopeValue | null>(null)
const LeaveScopeDirtyContext = createContext(false)

type Members = Readonly<Record<string, LeaveMember>>

function withoutMember(members: Members, id: string): Members {
  if (!(id in members)) return members
  return Object.fromEntries(Object.entries(members).filter(([key]) => key !== id))
}

/** Every unsaved area's label, once each, in the order the drafts registered. */
function labelsOf(members: readonly LeaveMember[]): string[] {
  return [...new Set(members.flatMap((member) => member.draft.dirtyLabels))]
}

/** Saves every draft in turn, past a failure; true when all of them saved. */
async function saveEvery(members: readonly LeaveMember[]): Promise<boolean> {
  let saved = true
  for (const member of members) {
    if (!(await member.draft.saveAll())) saved = false
  }
  return saved
}

function useMembers(onNavigate: (href: string) => void) {
  const [members, setMembers] = useState<Members>({})
  const go = useRef(onNavigate)
  go.current = onNavigate
  const value = useMemo<LeaveScopeValue>(() => ({
    upsert: (id, member) => setMembers((prev) => (prev[id] === member ? prev : { ...prev, [id]: member })),
    remove: (id) => setMembers((prev) => withoutMember(prev, id)),
    navigate: (href) => go.current(href),
  }), [])
  return { members, value }
}

export function LeaveScope({ children }: { readonly children: ReactNode }) {
  const router = useRouter()
  const [pending, setPending] = useState<Pending | null>(null)
  const leaving = useRef(false)
  const latest = useRef<{ all: readonly LeaveMember[]; unsaved: readonly LeaveMember[] }>({ all: [], unsaved: [] })
  const { members, value } = useMembers((href) => {
    const fromHref = window.location.href
    const asksNow = latest.current.all.some((member) => member.current().dirty && member.leaves(href, fromHref))
    if (asksNow) setPending({ kind: 'push', href })
    else router.push(href)
  })
  const all = useMemo(() => Object.values(members), [members])
  const unsaved = useMemo(() => all.filter((member) => member.draft.dirty), [all])
  const asks = useCallback<Asks>((toHref, fromHref) => unsaved.some((member) => member.leaves(toHref, fromHref)), [unsaved])
  latest.current = { all, unsaved }
  const dirty = unsaved.length > 0
  useLinkGuard(dirty, asks, setPending)
  useBackGuard(dirty, asks, setPending, leaving)
  useUnloadGuard(dirty)

  const decide = async (choice: 'save' | 'discard') => {
    const move = pending
    const asked = latest.current.unsaved
    if (choice === 'save' && !(await saveEvery(asked))) { setPending(null); return }
    if (choice === 'discard') asked.forEach((member) => member.draft.discardAll())
    setPending(null)
    if (!move) return
    if (move.kind === 'push') router.push(move.href)
    else goBackOnce(leaving)
  }

  const shown = unsaved[0] ?? all[0]
  const words = shown?.words ?? DEFAULT_LEAVE_WORDING
  const name = shown?.name ?? ''
  return (
    <LeaveScopeContext.Provider value={value}>
      <LeaveScopeDirtyContext.Provider value={dirty}>
        {children}
        <LeaveDialog
          open={pending !== null}
          title={words.title(name)}
          question={words.question(name, labelsOf(unsaved))}
          testId={shown?.dialogTestId}
          saving={all.some((member) => member.draft.saving)}
          onSave={() => { void decide('save') }}
          onDiscard={() => { void decide('discard') }}
          onStay={() => setPending(null)}
        />
      </LeaveScopeDirtyContext.Provider>
    </LeaveScopeContext.Provider>
  )
}

/** The scope above, or null when there is none. */
export function useLeaveScope(): LeaveScopeValue | null {
  return useContext(LeaveScopeContext)
}

/** Whether any draft in the scope above holds an unsaved change; false with no scope. */
export function useLeaveScopeDirty(): boolean {
  return useContext(LeaveScopeDirtyContext)
}
