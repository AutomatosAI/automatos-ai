'use client'

import { CodeGraphPanel } from '@/components/knowledge/CodeGraphPanel'

/** PRD-291 §4.10 — the CodeGraph section (`/documents/codegraph`). Moved from document-management.tsx. */
export function CodeGraphSection() {
  return (
    <div className="space-y-6">
      <CodeGraphPanel />
    </div>
  )
}
