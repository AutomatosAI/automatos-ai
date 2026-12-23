'use client'

import { useState } from 'react'
import { useSearchParams } from 'next/navigation'

import { MemoryTab } from '@/components/knowledge/memory-tab'
import { MEMORY_SEARCH_PARAM, memorySearchHref } from '@/lib/documents/memory-link'

/** The search Memory holds, against the one in its address. */
interface Held {
  /** The address's search, as last read. */
  readonly read: string
  /** The search the page is on: the one it opened with, or the last one made on it. */
  readonly on: string
  /** The search it opened with, and how many times it has opened: another one starts it again. */
  readonly openedWith: string
  readonly opening: number
}

function afterAddress(held: Held, asked: string): Held {
  if (asked === held.on) return { ...held, read: asked }
  return { read: asked, on: asked, openedWith: asked, opening: held.opening + 1 }
}

/**
 * PRD-291 §4.10 — the Memory section (`/documents/memory`). PRD-315 8.2: a memory found with ⌘K opens here with the
 * search that found it (`?q=`); another one found while Memory is open starts it again with that search. A search made
 * on the page is kept in the address too, so the same memory found again with ⌘K is a new address, and opens.
 */
export function MemorySection() {
  const asked = useSearchParams()?.get(MEMORY_SEARCH_PARAM)?.trim() ?? ''
  const [held, setHeld] = useState<Held>({ read: asked, on: asked, openedWith: asked, opening: 0 })
  if (asked !== held.read) setHeld(afterAddress(held, asked))

  const keepInAddress = (query: string) => {
    setHeld((prev) => ({ ...prev, on: query }))
    // The browser's own call, which the router follows: the page is neither fetched nor drawn again.
    window.history.replaceState(null, '', memorySearchHref(query))
  }
  return (
    <div className="space-y-6">
      <MemoryTab key={held.opening} initialQuery={held.openedWith} onSearched={keepInAddress} />
    </div>
  )
}
