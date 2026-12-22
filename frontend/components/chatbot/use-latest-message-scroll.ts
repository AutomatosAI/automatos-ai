'use client'

/**
 * PRD-315 2.13: a chat opens at its latest message and stays there while the person has not scrolled up
 * (lib/chat/latest-follower.ts). Someone reading further up is never moved, also when a message arrives;
 * sending a message of their own takes them to the end.
 */
import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react'

import { usePrefersReducedMotion } from '@/hooks/use-media-preferences'
import { createLatestFollower } from '@/lib/chat/latest-follower'

export interface LatestMessageScrollInput {
  /** The chat's first message: another one means another chat is on screen. */
  firstMessageId: string | undefined
  latestMessageId: string | undefined
  /** True from the moment the person sends a message until its reply is done. */
  sending: boolean
}

export interface LatestMessageScroll {
  /** Spread on the element that scrolls the messages, in whichever layout is on screen. */
  scroller: { ref: (node: HTMLDivElement | null) => void; style: CSSProperties }
  /** False while the person reads further up: the arrow to the latest message shows. */
  atLatest: boolean
  goToLatest: () => void
}

export function useLatestMessageScroll({ firstMessageId, latestMessageId, sending }: LatestMessageScrollInput): LatestMessageScroll {
  const [atLatest, setAtLatest] = useState(true)
  const [follower] = useState(() => createLatestFollower(setAtLatest))
  const reducedMotion = usePrefersReducedMotion()

  // A layout that is closing leaves the page after the next one is on it, so its `null` is not taken as
  // "no list": attaching the next list lets go of this one.
  const list = useRef<HTMLDivElement | null>(null)
  const ref = useCallback((node: HTMLDivElement | null) => {
    if (!node) return
    list.current = node
    follower.attach(node)
  }, [follower])
  useEffect(() => {
    if (list.current) follower.attach(list.current) // React's strict mode runs the clean-up below, then this again
    return () => follower.detach()
  }, [follower])

  const seen = useRef<{ firstMessageId?: string; sending: boolean }>({ sending: false })
  useLayoutEffect(() => {
    const openedOrSent = firstMessageId !== seen.current.firstMessageId || (sending && !seen.current.sending)
    seen.current = { firstMessageId, sending }
    if (openedOrSent) follower.goToLatest('auto')
    else follower.settle()
  }, [follower, firstMessageId, latestMessageId, sending])

  const goToLatest = useCallback(() => follower.goToLatest(reducedMotion ? 'auto' : 'smooth'), [follower, reducedMotion])

  // At the end the follower holds the place. Further up the browser does (scroll anchoring), so a picture
  // that loads above does not push away what the person is reading.
  return { scroller: { ref, style: { overflowAnchor: atLatest ? 'none' : 'auto' } }, atLatest, goToLatest }
}
