'use client'

import { BusinessGraphPanel } from '@/components/knowledge/BusinessGraphPanel'
import { GraphDiffBanner } from '@/components/knowledge/GraphDiffBanner'

/**
 * PRD-291 §4.10 — the Knowledge Graph section (`/documents/knowledge-graph`), the section the page called
 * `businessgraph` before it had an address. Its panel keeps its file name. Moved from document-management.tsx.
 */
export function KnowledgeGraphSection() {
  return (
    <div className="space-y-6">
      <GraphDiffBanner />
      <BusinessGraphPanel />
    </div>
  )
}
