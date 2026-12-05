'use client'

/**
 * PRD-292 §4.10 (US-208, D11) — the one line a workspace viewer reads at the top of the Command Center: the
 * shared read-only line ("You have read-only access.", `components/shared/page/read-only-line.tsx`), the same
 * the agent page draws. Nothing for anyone else, nor while the workspace is loading.
 */
import { ReadOnlyLine } from '@/components/shared/page/read-only-line'
import { useIsViewer } from './use-can-act'

export function ViewerNotice() {
  const viewer = useIsViewer()
  if (!viewer) return null
  return <ReadOnlyLine testId="cc-read-only" className="mt-4" />
}
