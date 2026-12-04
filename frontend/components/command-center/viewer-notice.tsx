'use client'

/**
 * PRD-292 §4.10 (US-208, D11) — the one line a workspace viewer reads at the top of the Command Center: the agent
 * page's words and look ("You have read-only access.", PRD-291 §4.7, `components/agents/page/agent-head.tsx`
 * ReadOnlyLine). Nothing for anyone else, nor while the workspace is loading.
 */
import { Lock } from 'lucide-react'

import { READ_ONLY } from '@/components/agents/page/agent-page-copy'
import { useIsViewer } from './use-can-act'

export function ViewerNotice() {
  const viewer = useIsViewer()
  if (!viewer) return null
  return (
    <div role="status" data-testid="cc-read-only"
      className="mt-4 flex items-center gap-2.5 rounded-lg border border-info/40 bg-info/10 px-3.5 py-2.5 text-sm text-foreground">
      <Lock className="h-4 w-4 shrink-0 text-info" aria-hidden="true" />
      {READ_ONLY}
    </div>
  )
}
