'use client'

/** PRD-326 Wave 2A (US-202, US-203): inline chat Blueprint Approval card lined up with Auto's bubble. */
import { BlueprintApprovalCard } from '@/components/chatbot/blueprint-approval-card'
import type { TurnBlueprintApproval } from '@/types'

export interface ThreadBlueprintApprovalProps {
  readonly card: TurnBlueprintApproval
  /** Wrapper class: defaults to Studio bubble alignment (themes pass their own). */
  readonly className?: string
}

export function ThreadBlueprintApproval({
  card,
  className = 'max-w-[92%] pl-11',
}: ThreadBlueprintApprovalProps) {
  return (
    <div className={className} data-testid="thread-blueprint-approval">
      <BlueprintApprovalCard card={card} defaultSourceRunId={card.source_run_id ?? ''} />
    </div>
  )
}
