'use client'

/**
 * PRD-315 8.5: where the keyboard is after a dialog closes. A dialog that a page opens from its own state has no
 * trigger to give the focus back to, so it went to the top of the page. This gives it back to what opened the dialog;
 * for an item of a menu, which is gone by then, to the button that menu hangs from.
 */
import { useCallback, useRef } from 'react'

const MENU = '[role="menu"]'

/** What the person opened the dialog from, given what had the focus. */
function openerOf(focused: Element | null): HTMLElement | null {
  const menu = focused?.closest(MENU)
  if (!menu) return focused instanceof HTMLElement && focused !== document.body ? focused : null
  // A menu is labelled by its button, and a menu inside a menu by an item of the one above.
  return openerOf(document.getElementById(menu.getAttribute('aria-labelledby') ?? ''))
}

/** The dialog's `onCloseAutoFocus`. It leaves the dialog's own rule in place when the opener is no longer on the page. */
export function useReturnFocus(open: boolean): (event: Event) => void {
  const opener = useRef<HTMLElement | null>(null)
  const wasOpen = useRef(false)
  // Read as the dialog is drawn: once it is on the page it has the focus, and the menu may have left.
  if (open && !wasOpen.current && typeof document !== 'undefined') opener.current = openerOf(document.activeElement)
  wasOpen.current = open

  return useCallback((event: Event) => {
    if (!opener.current?.isConnected) return
    event.preventDefault()
    opener.current.focus()
  }, [])
}
