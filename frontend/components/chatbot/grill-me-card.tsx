'use client'

/**
 * PRD-306 — an interview card: several decisions asked at once, one question at a time, then locked with its answers.
 *
 * Unlocked, it shows only to someone who can send the answers on (`send`). Every word on it is drawn as plain text:
 * no markup and no markdown, whoever wrote it. The state is hooks/use-grill-me-card.ts.
 */
import { ChevronLeft, ChevronRight, ListChecks, Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useGrillMeCard, type SendFollowUp } from '@/hooks/use-grill-me-card'
import { asSkipped, draftOf, isAnswered } from '@/lib/chat/grill-me-draft'
import type { TurnGrillMeCard } from '@/types'
import { GrillMeAnswers } from './grill-me-answers'
import { GrillMeQuestionFields } from './grill-me-question'

export const SKIP_LABEL = 'Skip / Let Auto decide'
export const SUBMIT_LABEL = 'Submit answers'
export const UNSENT = 'Your answers are saved, but the message was not sent.'
export const SEND_AGAIN = 'Send it now'

/** Where the choices also go, said before the person answers; null for a card linked to nothing. */
export function linkedNotice(card: Pick<TurnGrillMeCard, 'linkedTicket' | 'linkedDeliverable'>): string | null {
  const places = [
    card.linkedTicket === null ? '' : `the notes of ${card.linkedTicket}`,
    card.linkedDeliverable === null ? '' : `a decision log for ${card.linkedDeliverable}`,
  ]
  const named = places.filter(Boolean).join(' and ')
  return named ? `The options you choose are also saved to ${named}, where the workspace can read them. What you type is not.` : null
}

export interface GrillMeCardProps {
  readonly card: TurnGrillMeCard
  /** A name for `user:<id>`. */
  readonly nameOf: (answeredBy: string) => string
  /** Sends the answers on as the person's own message; without it the card can only be read once it is answered. */
  readonly send?: SendFollowUp
  /** Someone else answered first. */
  readonly onStale?: () => void
  readonly className?: string
}

type Interview = ReturnType<typeof useGrillMeCard>

function StepButtons({ interview }: { readonly interview: Interview }) {
  const { card, step, setStep, draft, busy, change, submit } = interview
  const question = card.questions[step]
  const last = step === card.questions.length - 1
  const ready = card.questions.every((asked) => isAnswered(draftOf(draft, asked.id)))
  const skip = () => {
    change(question.id, asSkipped)
    if (!last) setStep(step + 1)
  }
  return (
    <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">
      <Button type="button" variant="ghost" size="sm" disabled={step === 0 || busy} onClick={() => setStep(step - 1)}>
        <ChevronLeft aria-hidden className="mr-1 h-3.5 w-3.5" />
        Back
      </Button>
      <Button type="button" variant="ghost" size="sm" className="ml-auto" disabled={busy} onClick={skip}>
        {SKIP_LABEL}
      </Button>
      {last ? (
        <Button type="button" size="sm" disabled={!ready || busy} onClick={() => void submit()}>
          {busy && <Loader2 aria-hidden className="mr-1 h-3.5 w-3.5 animate-spin" />}
          {SUBMIT_LABEL}
        </Button>
      ) : (
        <Button type="button" size="sm" disabled={!isAnswered(draftOf(draft, question.id)) || busy} onClick={() => setStep(step + 1)}>
          Next
          <ChevronRight aria-hidden className="ml-1 h-3.5 w-3.5" />
        </Button>
      )}
    </div>
  )
}

function OpenInterview({ interview }: { readonly interview: Interview }) {
  const { card, step, draft, busy, error, change } = interview
  const question = card.questions[step]
  const linked = linkedNotice(card)
  return (
    <section aria-label={card.title} className="space-y-3 rounded-xl border border-border bg-card p-4 shadow-sm" data-testid="grill-me-card">
      <header className="space-y-1">
        <div className="flex items-start gap-2">
          <ListChecks aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
          <h3 className="min-w-0 flex-1 break-words text-sm font-semibold text-foreground">{card.title}</h3>
          <span className="shrink-0 text-xs text-muted-foreground" aria-live="polite">
            {`Question ${step + 1} of ${card.questions.length}`}
          </span>
        </div>
        {card.context && <p className="break-words text-xs text-muted-foreground">{card.context}</p>}
        {linked && <p className="text-xs text-muted-foreground">{linked}</p>}
      </header>
      <GrillMeQuestionFields
        key={question.id}
        name={`${card.cardId}-${question.id}`}
        question={question}
        draft={draftOf(draft, question.id)}
        disabled={busy}
        onChange={(next) => change(question.id, next)}
      />
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
      <StepButtons interview={interview} />
    </section>
  )
}

export function GrillMeCard({ card: asked, nameOf, send, onStale, className }: GrillMeCardProps) {
  const interview = useGrillMeCard(asked, { send, onStale })
  const { card, unsent, note, sendAgain } = interview
  if (!card.locked && !send) return null
  return (
    <div className={className}>
      {card.locked ? <GrillMeAnswers card={card} nameOf={nameOf} /> : <OpenInterview interview={interview} />}
      {note && <p role="status" className="pt-1 text-xs text-muted-foreground">{note}</p>}
      {unsent !== null && (
        <p role="status" className="flex flex-wrap items-center gap-2 pt-1 text-xs text-muted-foreground">
          {UNSENT}
          <Button type="button" variant="outline" size="sm" onClick={() => void sendAgain()}>{SEND_AGAIN}</Button>
        </p>
      )}
    </div>
  )
}
