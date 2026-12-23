'use client'

/**
 * PRD-293 §4.3 — a link into a section with a hash (`/settings/models#model-limit`,
 * `#model-provider-<name>`, lib/settings/models-links.ts) lands on the part it names.
 *
 * The browser looks for the hash's target when the page loads, while Settings still shows its loading state, so
 * it finds nothing. Once the section has mounted, and again for each new reading of the hash (a search result
 * opened on the section already open, Back and Forward: ./use-address-hash.ts), this scrolls to the target once:
 * at once when it is drawn, or as soon as it appears (a section draws most parts after its reads land, a folded
 * card after it opens), for at most `HASH_WAIT_MS`. A target inside a closed card opens the card first
 * (components/shared/fold/open-folds.ts), and is scrolled to once it shows.
 */
import { useEffect } from 'react'

import { isFoldedAway, openFoldsFor } from '@/components/shared/fold/open-folds'
import { useAddressHash } from './use-address-hash'

/** How long a section's parts may take to appear before the hash is given up on. */
const HASH_WAIT_MS = 10_000

/** The element id a hash names, or null when it names none. */
function hashTargetId(hash: string): string | null {
  const bare = hash.replace(/^#/, '')
  if (!bare) return null
  try {
    return decodeURIComponent(bare)
  } catch {
    return bare
  }
}

/** How far a try got: the target is not drawn yet, a closed card was asked to open, or the page went to it. */
type Reached = 'absent' | 'opening' | 'there'

/** Scrolls to the element when it is in the page and no closed card hides it; asks the ones that do to open. */
function scrollToElement(id: string): Reached {
  const target = document.getElementById(id)
  if (!target) return 'absent'
  if (openFoldsFor(target)) return 'opening'
  target.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  return 'there'
}

/**
 * Scrolls to the hash's target once, waiting for it to appear; returns the clean-up. A card seen the moment it is
 * drawn may not be listening yet, so one that was asked to open is asked again on the next frame until it has.
 */
function scrollWhenDrawn(id: string): () => void {
  let frame = 0
  const observer = new MutationObserver(() => attempt())
  const timer = window.setTimeout(() => stop(), HASH_WAIT_MS)
  function stop() {
    observer.disconnect()
    window.clearTimeout(timer)
    window.cancelAnimationFrame(frame)
  }
  function attempt() {
    const reached = scrollToElement(id)
    if (reached === 'there') stop()
    if (reached !== 'opening') return
    window.cancelAnimationFrame(frame)
    frame = window.requestAnimationFrame(attempt)
  }
  observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['hidden'] })
  attempt()
  return stop
}

/** Call in the open section: on its mount and on each new reading of the hash, scroll once to what it names. */
export function useScrollToHash(): void {
  const address = useAddressHash()
  useEffect(() => {
    const id = address ? hashTargetId(address.hash) : null
    return id ? scrollWhenDrawn(id) : undefined
  }, [address])
}

/**
 * For a section that moves a part once a read has landed (`settled`): a provider a link names can turn out to be one
 * to add, and then sits in a closed card after the page went to it. It is followed there, once.
 */
export function useFollowHashOnce(settled: boolean): void {
  useEffect(() => {
    const id = settled ? hashTargetId(window.location.hash) : null
    const target = id ? document.getElementById(id) : null
    return id && target && isFoldedAway(target) ? scrollWhenDrawn(id) : undefined
  }, [settled])
}
