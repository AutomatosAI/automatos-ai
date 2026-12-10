'use client'

/**
 * PRD-298 §4.8: what a Playbook run view shows about a review gate. A step that ran more
 * than once says so; a gate step shows each round's verdict, and its feedback when the row
 * is expanded. A step with no repeats and no review renders nothing here.
 */
import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'
import type { ReviewOutcome, ReviewVerdict, StepReview } from './types'

const OUTCOME_TEXT: Record<ReviewOutcome, string> = {
  continued: 'the run carried on',
  sent_back: 'sent back',
  asked_owner: 'the run stopped and asked you',
}

const VERDICT_LABELS: Record<ReviewVerdict, string> = {
  approve: 'Approved',
  request_changes: 'Asked for changes',
  escalate: 'Asked for a person',
  unreadable: 'No readable verdict',
}

const VERDICT_TONES: Record<ReviewVerdict, string> = {
  approve: 'bg-success/10 text-success border-success/30',
  request_changes: 'bg-warning/10 text-warning border-warning/30',
  escalate: 'bg-primary/10 text-primary border-primary/30',
  unreadable: 'bg-destructive/10 text-destructive border-destructive/30',
}

/** What the round did. Only a send-back names a step: the record's `sent_back_to` is null otherwise. */
function outcomeText(review: StepReview): string {
  if (review.outcome === 'sent_back' && review.sent_back_to != null) return `sent back to step ${review.sent_back_to}`
  return OUTCOME_TEXT[review.outcome] ?? ''
}

function VerdictBadge({ verdict }: { verdict: ReviewVerdict }) {
  return (
    <Badge variant="outline" className={cn('text-[10px] h-4', VERDICT_TONES[verdict])}>
      {VERDICT_LABELS[verdict] ?? VERDICT_LABELS.unreadable}
    </Badge>
  )
}

/** "ran 3 times", only for a step that ran more than once. */
export function RunCount({ runs }: { runs: number }) {
  if (runs < 2) return null
  return <span className="text-[10px] text-muted-foreground">ran {runs} times</span>
}

/** On a step's row: how many times it ran (when more than once) and each round's verdict, in run order. */
export function StepRunsLine({ runs, rounds }: { runs: number; rounds: readonly StepReview[] }) {
  if (runs < 2 && rounds.length === 0) return null
  return (
    <div className="flex flex-wrap items-center gap-1 mt-1">
      <RunCount runs={runs} />
      {rounds.map((review, i) => (
        <VerdictBadge key={i} verdict={review.verdict} />
      ))}
    </div>
  )
}

/** Each round's verdict, what it did and its feedback, in run order: in a gate step's expanded row. */
export function ReviewRoundFeedback({ rounds }: { rounds: readonly StepReview[] }) {
  if (rounds.length === 0) return null
  return (
    <div className="space-y-1">
      <span className="text-[10px] uppercase text-muted-foreground font-medium">Review</span>
      {rounds.map((review, i) => (
        <div key={i} className="bg-white/5 rounded-lg p-2 text-xs">
          <div className="flex items-center gap-2">
            <span className="text-[10px] text-muted-foreground">Round {i + 1}</span>
            <VerdictBadge verdict={review.verdict} />
            <span className="text-[10px] text-muted-foreground">{outcomeText(review)}</span>
          </div>
          {review.feedback && (
            <pre className="text-xs text-foreground/80 max-h-32 overflow-auto whitespace-pre-wrap mt-1">{review.feedback}</pre>
          )}
        </div>
      ))}
    </div>
  )
}
