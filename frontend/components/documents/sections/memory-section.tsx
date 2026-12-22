'use client'

import { useSearchParams } from 'next/navigation'

import { MemoryTab } from '@/components/knowledge/memory-tab'
import { MEMORY_SEARCH_PARAM } from '@/lib/documents/memory-link'

/**
 * PRD-291 §4.10 — the Memory section (`/documents/memory`). PRD-315 8.2: a memory found with ⌘K opens here with the
 * search that found it (`?q=`); another one found while Memory is open starts it again with that search.
 */
export function MemorySection() {
  const asked = useSearchParams()?.get(MEMORY_SEARCH_PARAM)?.trim() ?? ''
  return (
    <div className="space-y-6">
      <MemoryTab key={asked} initialQuery={asked} />
    </div>
  )
}
