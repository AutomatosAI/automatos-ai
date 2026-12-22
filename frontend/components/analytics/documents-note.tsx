'use client'

import { DOCUMENTS_LABEL, notCounting } from '@/hooks/unified-analytics/documents'

/**
 * What the documents figure leaves out, on a line of its own under the figures (PRD-315 3.3): a Classic tile has no
 * room for it beside its number. Nothing when agents wrote none.
 */
export function DocumentsNote({ agentOutputs }: { readonly agentOutputs: number }) {
  const leftOut = notCounting(agentOutputs)
  if (!leftOut) return null
  return <p className="text-xs text-muted-foreground">{DOCUMENTS_LABEL} · {leftOut}</p>
}
