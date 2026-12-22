'use client'

/**
 * PRD-300 D24 (editing in place) — the sentence of an edit that was refused, said where it was made: briefly on the
 * part (a drop, a width, a title), or in the place that stays open ("More", "Add to this dashboard") until the next
 * edit. Nothing changed, so the sentence is all there is to see.
 */
import { useEffect, useState } from 'react'

import { cn } from '@/lib/utils'

import type { Refusal } from './use-dashboard-editor'

/** How long a refusal stays on a part (ms). */
export const REFUSAL_SHOWN_MS = 4_000

const NOTE = 'rounded-md border border-border bg-popover px-2.5 py-1.5 text-[12px] leading-[1.4] text-foreground shadow-sm'

function BriefNote({ sentence, className, testId }: { sentence: string; className?: string; testId: string }) {
  const [shown, setShown] = useState(true)
  useEffect(() => {
    const timer = setTimeout(() => setShown(false), REFUSAL_SHOWN_MS)
    return () => clearTimeout(timer)
  }, [])
  if (!shown) return null
  return (
    <p role="alert" className={cn(NOTE, className)} data-testid={testId}>
      {sentence}
    </p>
  )
}

export interface RefusedNoteProps {
  readonly refused: Refusal | null
  /** The part (or place) this note belongs to. */
  readonly at: string
  /** Gone after a few seconds; otherwise there until the next edit. */
  readonly brief?: boolean
  readonly className?: string
  readonly testId: string
}

export function RefusedNote({ refused, at, brief = false, className, testId }: RefusedNoteProps) {
  if (refused === null || refused.at !== at) return null
  if (brief) return <BriefNote key={refused.count} sentence={refused.sentence} className={className} testId={testId} />
  return (
    <p role="alert" className={cn(NOTE, className)} data-testid={testId}>
      {refused.sentence}
    </p>
  )
}
