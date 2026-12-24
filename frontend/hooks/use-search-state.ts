'use client'

/**
 * Whether the global search is open, and what is typed in it. It is kept outside the dialog because the dialog's code
 * is fetched after the page: ⌘K has to open the search, and keep what is typed, before that code has arrived
 * (components/global-search-host.tsx). The dialog reads the same state once it draws (use-global-search.ts).
 *
 * The key and the event are listened for while anything reads this state, once however many read it. When the last
 * reader goes, the search is closed and empty again.
 */
import { useSyncExternalStore } from 'react'

import { GLOBAL_SEARCH_OPEN_EVENT } from '@/lib/global-search-event'

interface SearchState {
  readonly open: boolean
  readonly query: string
}

const CLOSED: SearchState = { open: false, query: '' }

let state: SearchState = CLOSED
const readers = new Set<() => void>()

function update(next: SearchState): void {
  if (next.open === state.open && next.query === state.query) return
  state = next
  readers.forEach((changed) => changed())
}

/** Opens or closes the search; what is typed in it stays. */
export function setSearchOpen(open: boolean): void {
  update({ ...state, open })
}

export function setSearchQuery(query: string): void {
  update({ ...state, query })
}

/** Closes the search and empties it, so its results go too. */
export function closeSearch(): void {
  update(CLOSED)
}

/** Adds one typed character. */
export function typeIntoSearch(character: string): void {
  setSearchQuery(state.query + character)
}

/** Takes the last character off, as Backspace does. */
export function eraseFromSearch(): void {
  setSearchQuery(Array.from(state.query).slice(0, -1).join(''))
}

/** ⌘K / Ctrl+K opens the search, or closes it. */
function onKeyDown(event: KeyboardEvent): void {
  if (!(event.metaKey || event.ctrlKey) || event.key !== 'k') return
  event.preventDefault()
  setSearchOpen(!state.open)
}

/** A header's search button opens it with an event. */
const onOpenEvent = (): void => setSearchOpen(true)

function subscribe(changed: () => void): () => void {
  if (readers.size === 0) {
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener(GLOBAL_SEARCH_OPEN_EVENT, onOpenEvent)
  }
  readers.add(changed)
  return () => {
    readers.delete(changed)
    if (readers.size > 0) return
    window.removeEventListener('keydown', onKeyDown)
    window.removeEventListener(GLOBAL_SEARCH_OPEN_EVENT, onOpenEvent)
    state = CLOSED
  }
}

const isOpen = (): boolean => state.open
const queryNow = (): string => state.query

export function useSearchOpen(): boolean {
  return useSyncExternalStore(subscribe, isOpen, () => CLOSED.open)
}

export function useSearchQuery(): string {
  return useSyncExternalStore(subscribe, queryNow, () => CLOSED.query)
}
