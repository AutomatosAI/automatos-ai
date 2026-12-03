'use client'

import { MemoryTab } from '@/components/knowledge/memory-tab'

/** PRD-291 §4.10 — the Memory section (`/documents/memory`). Moved from document-management.tsx. */
export function MemorySection() {
  return (
    <div className="space-y-6">
      <MemoryTab />
    </div>
  )
}
