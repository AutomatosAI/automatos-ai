'use client'

import { useCallback, useEffect, useRef, type FocusEvent } from 'react'

/** Where a person types: a field, the code editor, or the terminal's command line. */
const TYPING_IN = 'input, textarea, select, [contenteditable="true"], [role="textbox"], .monaco-editor'

/** What can be open over the page: Escape closes that, never the page under it. */
const OPEN_OVER_THE_PAGE = '[role="dialog"], [role="alertdialog"], [role="menu"], [role="listbox"]'

const isTypingIn = (element: Element | null) => element?.closest(TYPING_IN) != null

/**
 * PRD-315 2.34 — Escape closes a full-page view for a person who came to look, and does nothing for one at work in it.
 *
 * It leaves only while no field, editor or terminal in the view has had the focus (nothing can have been edited
 * without it, so unsaved work is never lost), nothing is open over the page, the person is not typing elsewhere on it,
 * and nothing else has answered the key. The view's own Back button works whatever this decides.
 *
 * Spread the answer on the view's element: it tells the hook where the focus has been.
 */
export function useEscapeToLeave(leave: () => void) {
  const workedIn = useRef(false)
  const overlayWasOpen = useRef(false)

  useEffect(() => {
    // Read before anything answers the key: a dialog is already gone by the time the key reaches the window.
    const noteOverlay = (event: KeyboardEvent) => {
      if (event.key === 'Escape') overlayWasOpen.current = document.querySelector(OPEN_OVER_THE_PAGE) !== null
    }
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented) return
      if (workedIn.current || overlayWasOpen.current || isTypingIn(document.activeElement)) return
      event.preventDefault()
      leave()
    }
    window.addEventListener('keydown', noteOverlay, true)
    window.addEventListener('keydown', onKeyDown)
    return () => {
      window.removeEventListener('keydown', noteOverlay, true)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [leave])

  const onFocusCapture = useCallback((event: FocusEvent<HTMLElement>) => {
    if (isTypingIn(event.target)) workedIn.current = true
  }, [])
  return { onFocusCapture }
}
