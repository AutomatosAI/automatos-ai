'use client'

import { CodeGraphPanel } from '@/components/knowledge/CodeGraphPanel'

interface CodeGraphSectionProps {
  /** Whether the dialog that indexes a repository is open: the page's head opens it (PRD-315 4.13). */
  readonly adding: boolean
  readonly onAddingChange: (open: boolean) => void
}

/** PRD-291 §4.10 — the CodeGraph section (`/documents/codegraph`). Moved from document-management.tsx. */
export function CodeGraphSection({ adding, onAddingChange }: CodeGraphSectionProps) {
  return (
    <div className="space-y-6">
      <CodeGraphPanel indexOpen={adding} onIndexOpenChange={onAddingChange} />
    </div>
  )
}
