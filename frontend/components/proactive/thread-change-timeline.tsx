'use client'

/** PRD-326 Wave 1 (US-104): inline chat Change Timeline card lined up with Auto's bubble. */
import { ChangeTimelineCard } from '@/components/chatbot/change-timeline-card'
import type { TurnChangeTimeline } from '@/types'

export interface ThreadChangeTimelineProps {
  readonly timeline: TurnChangeTimeline
  /** Wrapper class: defaults to Studio bubble alignment (themes pass their own). */
  readonly className?: string
}

export function ThreadChangeTimeline({
  timeline,
  className = 'max-w-[92%] pl-11',
}: ThreadChangeTimelineProps) {
  return (
    <div className={className} data-testid="thread-change-timeline">
      <ChangeTimelineCard timeline={timeline} />
    </div>
  )
}
