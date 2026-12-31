'use client'

import { useEffect } from 'react'

/**
 * Scrolls to the part of the page its address names (`#spec`) once that part is drawn. A browser does this only for
 * what is on the page when it opens, and a page that loads its content first has nothing there yet.
 */
export function useScrollToHash(ready: boolean): void {
  useEffect(() => {
    if (!ready) return
    let id: string
    try {
      id = decodeURIComponent(window.location.hash.slice(1))
    } catch {
      return
    }
    if (id) document.getElementById(id)?.scrollIntoView?.({ block: 'start' })
  }, [ready])
}
