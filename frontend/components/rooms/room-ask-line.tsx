'use client'

/**
 * PRD-289 Wave 2 (D14, US-205) — an ask between agents, or the answer to one, as one compact muted line in the room:
 * "Scout asked Ada · waiting", "Ada answered Scout". The line is a disclosure (the design system's Collapsible): it is
 * closed at first, and opens to the ask's or the answer's text, drawn as a room message's text is. A waiting ask shows
 * the page's spinner; a refused or timed-out ask shows its reason when one is known. The words are the view model's
 * (lib/rooms/message-view.ts); this file only draws them. An interview on the message (PRD-306) waits for a person, so
 * it shows while the line is closed.
 */
import { useState } from 'react'
import { ArrowRightLeft, ChevronRight, CornerDownRight, Loader2 } from 'lucide-react'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import type { AskLineView, RoomMessageView } from '@/lib/rooms/message-view'
import { cn } from '@/lib/utils'
import { MessageBody, MessageTime, RoomInterviewCard, type RoomInterviews } from './room-message'

/** The colour of each state, by meaning; an unknown state is muted. */
const STATE_TONES: Readonly<Record<string, string>> = Object.freeze({
  waiting: 'text-muted-foreground',
  answered: 'text-success',
  refused: 'text-destructive',
  timed_out: 'text-warning',
})

function AskStateMark({ line }: { line: AskLineView }) {
  if (!line.stateLabel) return null
  const tone = (line.state && STATE_TONES[line.state]) || 'text-muted-foreground'
  return (
    <span className={cn('inline-flex items-center gap-1', tone)}>
      <span aria-hidden className="text-muted-foreground">·</span>
      {line.waiting && <Loader2 aria-hidden className="h-3 w-3 animate-spin" />}
      {line.stateLabel}
    </span>
  )
}

export function RoomAskLine({ view, interviews }: { view: RoomMessageView; interviews?: RoomInterviews }) {
  const [open, setOpen] = useState(false)
  const line = view.line
  if (!line) return null
  const Icon = view.kind === 'answer' ? CornerDownRight : ArrowRightLeft
  return (
    <li className="px-2 py-0.5 text-xs text-muted-foreground" data-ask-line={view.kind} aria-busy={line.waiting || undefined}>
      <Collapsible open={open} onOpenChange={setOpen}>
        <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-0.5">
          <CollapsibleTrigger className="group flex min-w-0 items-center gap-1 rounded-md hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            <ChevronRight aria-hidden className="h-3 w-3 shrink-0 transition-transform group-data-[state=open]:rotate-90" />
            <Icon aria-hidden className="h-3 w-3 shrink-0 text-agent" />
            <span className="truncate">{line.sentence}</span>
          </CollapsibleTrigger>
          <AskStateMark line={line} />
          <MessageTime at={view.createdAt} />
        </div>
        {line.reason && <p className="pl-4">{line.reason}</p>}
        <CollapsibleContent className="ml-1.5 mt-1 border-l-2 border-border pl-3 text-foreground">
          <MessageBody view={view} />
        </CollapsibleContent>
        <RoomInterviewCard view={view} interviews={interviews} />
      </Collapsible>
    </li>
  )
}
