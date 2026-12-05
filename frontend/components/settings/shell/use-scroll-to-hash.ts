'use client'

/**
 * PRD-293 §4.3 — a link into a section with a hash (`/settings/models#model-limit`,
 * `#model-provider-<name>`, lib/settings/models-links.ts) lands on the part it names.
 *
 * The browser looks for the hash's target when the page loads, while Settings still shows its loading state, so
 * it finds nothing. Once the section has mounted, this scrolls to the target once: at once when it is drawn, or
 * as soon as it appears (a section draws most parts after its reads land), for at most `HASH_WAIT_MS`.
 */
import { useEffect } from 'react'

/** How long a section's parts may take to appear before the hash is given up on. */
const HASH_WAIT_MS = 10_000

/** The element id the address's hash names, or null when it names none. */
function hashTargetId(): string | null {
  const bare = window.location.hash.replace(/^#/, '')
  if (!bare) return null
  try {
    return decodeURIComponent(bare)
  } catch {
    return bare
  }
}

/** Scrolls to the element when it is in the page; says whether it was. */
function scrollToElement(id: string): boolean {
  const target = document.getElementById(id)
  if (!target) return false
  target.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  return true
}

/** Scrolls to the hash's target once, waiting for it to appear; returns the clean-up. */
function scrollWhenDrawn(id: string): () => void {
  if (scrollToElement(id)) return () => {}
  const observer = new MutationObserver(() => {
    if (scrollToElement(id)) stop()
  })
  const timer = window.setTimeout(() => stop(), HASH_WAIT_MS)
  function stop() {
    observer.disconnect()
    window.clearTimeout(timer)
  }
  observer.observe(document.body, { childList: true, subtree: true })
  return stop
}

/** Call in the open section: on its mount, scroll once to the target the address's hash names. */
export function useScrollToHash(): void {
  useEffect(() => {
    const id = hashTargetId()
    return id ? scrollWhenDrawn(id) : undefined
  }, [])
}
