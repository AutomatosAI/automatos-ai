'use client'

/** PRD-320 US-204: the workflow a reply drafted, or the form that starts one, lined up with the message's bubble. */
import { WorkflowChatCard } from '@/components/workflow-engine/chat-card'
import type { TurnWorkflowCard } from '@/types'

export interface ThreadWorkflowProps {
  readonly card: TurnWorkflowCard
  /** The wrapper's class: by default Studio's, lined up with the bubble (a theme's ReplyExtras passes its own). */
  readonly className?: string
}

export function ThreadWorkflow({ card, className = 'max-w-[92%] pl-11' }: ThreadWorkflowProps) {
  return <div className={className} data-testid="thread-workflow"><WorkflowChatCard card={card} /></div>
}
