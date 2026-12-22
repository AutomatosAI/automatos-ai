'use client'

/**
 * PRD-315 5.6 — keeps one piece of the page alive while the layout around it changes. The chat draws its message box
 * in a different place in each layout (a new chat, a thread, beside the canvas), and a card that sits above the box
 * must stay closed when the person closed it, whatever they open next. So the card is drawn once, into an element of
 * its own (`host`, with createPortal), and each layout's `slot` takes that element in.
 */
import { useCallback, useEffect, useState } from 'react'

export interface KeptSlot {
  /** Where the kept piece is drawn; null until the page is in the browser. */
  readonly host: HTMLElement | null
  /** Put on the empty element that should hold it. The last one on the page has it. */
  readonly slot: (element: HTMLElement | null) => void
}

export function useKeptSlot(className: string): KeptSlot {
  const [host, setHost] = useState<HTMLElement | null>(null)

  useEffect(() => {
    const element = document.createElement('div')
    element.className = className
    setHost(element)
    return () => element.remove()
  }, [className])

  const slot = useCallback((element: HTMLElement | null) => {
    if (element && host) element.appendChild(host)
  }, [host])

  return { host, slot }
}
