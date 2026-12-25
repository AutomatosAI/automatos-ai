'use client'

/**
 * Keeps the message box alive while the layout around it changes. The chat draws the box in a different place in each
 * layout (a new chat, a thread, beside the canvas, beside a document), and what the person has typed and attached must
 * survive the move, also when a reply opens the canvas while they write. So the box is drawn once, into an element of
 * its own (`host`, with createPortal), and each layout's `slot` takes that element in. The focus goes with it.
 */
import { useCallback, useRef, useState } from 'react'

export interface KeptComposer {
  /** Where the box is drawn; null only on the server. */
  readonly host: HTMLElement | null
  /** Put on the empty element that should hold the box. The last one on the page has it. */
  readonly slot: (element: HTMLElement | null) => void
}

function focusedIn(host: HTMLElement): HTMLElement | null {
  const active = document.activeElement
  return active instanceof HTMLElement && host.contains(active) ? active : null
}

function nothingFocused(): boolean {
  return document.activeElement === null || document.activeElement === document.body
}

export function useKeptComposer(): KeptComposer {
  const [host] = useState(() => (typeof document === 'undefined' ? null : document.createElement('div')))
  const hadFocus = useRef<HTMLElement | null>(null)

  const slot = useCallback((element: HTMLElement | null) => {
    if (!host) return
    if (!element) {
      // React lets go of a layout just before taking it off the page, so the focus can still be read.
      hadFocus.current = focusedIn(host)
      // The next layout takes the box in at once, or not at all: a later one does not pull the focus back.
      queueMicrotask(() => {
        hadFocus.current = null
      })
      return
    }
    const focused = focusedIn(host) ?? hadFocus.current
    hadFocus.current = null
    element.appendChild(host)
    if (focused && nothingFocused()) focused.focus({ preventScroll: true })
  }, [host])

  return { host, slot }
}
