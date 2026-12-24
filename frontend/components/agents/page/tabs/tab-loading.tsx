'use client'

/**
 * What a tab shows while its code is on the way: the same rows the agent's own loading state ends on
 * (../agent-page-states.tsx), so the page reads as one load and does not move in between.
 */
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { Skeleton } from '@/components/ui/skeleton'
import { LOADING_AGENT } from '../agent-page-copy'

const ROW_OPACITIES = [1, 0.7, 0.45] as const

export function TabLoading() {
  return (
    <div aria-busy="true" className="flex flex-col gap-4" data-testid="agent-tab-loading">
      {ROW_OPACITIES.map((opacity) => (
        <Skeleton key={opacity} className={`h-10 rounded-lg ${READABLE_CLASS}`} style={{ opacity }} />
      ))}
      <span role="status" className="text-xs text-muted-foreground">{LOADING_AGENT}</span>
    </div>
  )
}
