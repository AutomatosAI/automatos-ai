'use client'

/**
 * The global search, mounted once by components/providers.tsx. The dialog and what it searches with
 * (components/shared/global-search.tsx) are not part of a page's first load: they are fetched once the browser is idle
 * for a person in a workspace, or at once when somebody opens the search first.
 *
 * ⌘K opens the search at once either way (hooks/use-search-state.ts). While the code is on its way a stand-in of the
 * same shape is drawn, and what is typed goes into the search, so the first keys are not lost.
 */
import { useCallback, useEffect, useLayoutEffect, useState, type ComponentType } from 'react'
import { createPortal } from 'react-dom'
import { Search } from 'lucide-react'
import { toast } from 'sonner'

import { closeSearch, eraseFromSearch, typeIntoSearch, useSearchOpen, useSearchQuery } from '@/hooks/use-search-state'
import { ThemeChoiceSync } from '@/lib/theme-host/choice-sync'
import { useWorkspaceOptional } from './workspace-provider'

const SEARCH_NOT_LOADED = 'Search could not be loaded. Try again.'
/** The attribute cmdk gives the dialog's text box. */
const DIALOG_INPUT = 'cmdk-input'
/** Safari has no requestIdleCallback: there the code is fetched this long after the workspace is known. */
const IDLE_FALLBACK_MS = 2_000

const loadDialog = () => import('./shared/global-search').then((loaded) => loaded.GlobalSearch)

/** Runs `work` when the browser is idle; the answer cancels it. */
function whenIdle(work: () => void): () => void {
  if (typeof window.requestIdleCallback !== 'function') {
    const timer = window.setTimeout(work, IDLE_FALLBACK_MS)
    return () => window.clearTimeout(timer)
  }
  const idle = window.requestIdleCallback(work)
  return () => window.cancelIdleCallback(idle)
}

/** The dialog once its code is here; null until then. */
function useDialog(open: boolean, workspaceId: string | null): ComponentType | null {
  const [Dialog, setDialog] = useState<ComponentType | null>(null)
  const missing = Dialog === null

  useEffect(() => {
    if (!missing || workspaceId === null) return
    return whenIdle(() => {
      loadDialog()
        .then((loaded) => setDialog(() => loaded))
        // Nobody asked for it yet: opening the search tries again, and says so if it fails.
        .catch((error: unknown) => console.warn('[search] could not be fetched ahead of time', error))
    })
  }, [missing, workspaceId])

  useEffect(() => {
    if (!missing || !open) return
    let waiting = true
    loadDialog()
      .then((loaded) => setDialog(() => loaded))
      .catch((error: unknown) => {
        console.error('[search] could not be loaded', error)
        if (!waiting) return
        closeSearch()
        toast.error(SEARCH_NOT_LOADED)
      })
    return () => { waiting = false }
  }, [missing, open])

  return Dialog
}

/** ⌘C, Ctrl+V and the like, which are not typing. AltGr reads as Ctrl on some keyboards, and does type. */
function isShortcut(event: KeyboardEvent): boolean {
  return (event.metaKey || event.ctrlKey) && !event.getModifierState('AltGraph')
}

/** One key pressed before the dialog has a text box: a character, Backspace or Escape. The others do nothing yet. */
function takeKey(event: KeyboardEvent): void {
  if (event.isComposing || isShortcut(event)) return
  event.preventDefault()
  event.stopPropagation()
  if (event.key === 'Escape') closeSearch()
  else if (event.key === 'Backspace') eraseFromSearch()
  else if (Array.from(event.key).length === 1) typeIntoSearch(event.key)
}

function isDialogInput(element: EventTarget | null): element is HTMLInputElement {
  return element instanceof HTMLInputElement && element.hasAttribute(DIALOG_INPUT)
}

/** Takes what is typed from the moment the search opens until the dialog's own text box has the focus. */
function EarlyTyping({ onDialogReady }: { readonly onDialogReady: () => void }) {
  // A layout effect: it listens before the dialog, drawn in the same pass, moves the focus.
  useLayoutEffect(() => {
    const onFocusIn = ({ target }: FocusEvent) => {
      if (!isDialogInput(target)) return
      // A dialog selects its first box's text as it opens, and the next key would replace what was typed: put the
      // cursor after it, once the dialog has made its selection.
      queueMicrotask(() => target.setSelectionRange(target.value.length, target.value.length))
      onDialogReady()
    }
    window.addEventListener('keydown', takeKey, true)
    document.addEventListener('focusin', onFocusIn)
    return () => {
      window.removeEventListener('keydown', takeKey, true)
      document.removeEventListener('focusin', onFocusIn)
    }
  }, [onDialogReady])
  return null
}

/** The dialog's shape, with what is typed so far in place of its text box. */
function SearchStandIn() {
  const query = useSearchQuery()
  return createPortal(
    <>
      <button
        type="button"
        tabIndex={-1}
        aria-label="Close search"
        className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm"
        onClick={closeSearch}
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Command menu"
        aria-busy="true"
        data-testid="search-stand-in"
        style={{ transform: 'translate(-50%, -50%)' }}
        className="glass-card card-glow fixed left-[50%] top-[50%] z-50 w-[calc(100%-2rem)] max-w-lg overflow-hidden shadow-lg"
      >
        <div className="flex w-full flex-col overflow-hidden rounded-2xl bg-popover/90 text-popover-foreground backdrop-blur-lg">
          <div className="flex h-12 items-center border-b px-3 text-sm">
            <Search className="mr-2 h-5 w-5 shrink-0 opacity-50" aria-hidden="true" />
            <span className="truncate">{query}</span>
          </div>
          <div className="h-[300px] py-6 text-center text-sm" role="status">Loading search...</div>
        </div>
      </div>
    </>,
    document.body,
  )
}

export function GlobalSearchHost() {
  const open = useSearchOpen()
  const workspaceId = useWorkspaceOptional()?.workspace?.id ?? null
  const Dialog = useDialog(open, workspaceId)
  const [dialogReady, setDialogReady] = useState(false)
  const handOver = useCallback(() => setDialogReady(true), [])

  // Another workspace: what was searched for, and found, in the last one goes.
  useEffect(() => (workspaceId === null ? undefined : closeSearch), [workspaceId])

  return (
    <>
      {/* Mounted for good, not only until the dialog brings its own: a check still under way when the dialog arrives
          has to see the style the tab is on when its answer lands. The dialog's then finds the workspace checked. */}
      <ThemeChoiceSync />
      {Dialog && <Dialog />}
      {open && !dialogReady && <EarlyTyping onDialogReady={handOver} />}
      {open && !Dialog && <SearchStandIn />}
    </>
  )
}
