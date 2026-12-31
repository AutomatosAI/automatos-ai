'use client'

import { useEffect } from 'react'

/** Opens every closed `<details>` around an element, so that it can be seen. */
function openAround(element: HTMLElement): void {
  for (let around = element.closest('details'); around; around = around.parentElement?.closest('details') ?? null) {
    around.open = true
  }
}

function showHash(): void {
  let id: string
  try {
    id = decodeURIComponent(window.location.hash.slice(1))
  } catch {
    return
  }
  const target = id ? document.getElementById(id) : null
  if (!target) return
  openAround(target)
  target.scrollIntoView?.({ block: 'start' })
}

/**
 * Shows the part of the page its address names (`#spec`) once that part is drawn: scrolls to it, and opens the closed
 * `<details>` it is in. A browser does this only for what is on the page when it opens, and a page that loads its
 * content first has nothing there yet.
 */
export function useScrollToHash(ready: boolean): void {
  useEffect(() => {
    if (!ready) return undefined
    showHash()
    window.addEventListener('hashchange', showHash)
    return () => window.removeEventListener('hashchange', showHash)
  }, [ready])
}
