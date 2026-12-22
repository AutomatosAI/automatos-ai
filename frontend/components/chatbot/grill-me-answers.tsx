/** PRD-306 — an answered interview card: each question with its answer, who gave them and when. Read only. */
import { CheckCircle2 } from 'lucide-react'
import { formatAbsoluteDate, formatRelative } from '@/lib/format-relative'
import type { GrillMeAnswer, GrillMeQuestion, TurnGrillMeCard } from '@/types'

export const LEFT_TO_AUTO = 'Skipped: left to Auto'
const NO_TEXT = 'Answered in their own words'

function chosenLabels(question: GrillMeQuestion, answer: GrillMeAnswer): string {
  return question.options.filter((option) => answer.selectedOptionIds.includes(option.id)).map((option) => option.label).join('; ')
}

function Answer({ question, answer }: { readonly question: GrillMeQuestion; readonly answer: GrillMeAnswer }) {
  const chosen = chosenLabels(question, answer)
  // An erased person's own words are gone from the saved card; the answer they gave still counts as one.
  const nothingLeft = !answer.skipped && chosen === '' && answer.otherText === null
  return (
    <div className="rounded-lg bg-muted/40 px-3 py-2">
      <dt className="break-words text-xs text-muted-foreground">{question.prompt}</dt>
      <dd className="mt-0.5 space-y-0.5 text-sm font-medium text-foreground">
        {answer.skipped && <p>{LEFT_TO_AUTO}</p>}
        {chosen !== '' && <p className="break-words">{chosen}</p>}
        {answer.otherText !== null && <p className="whitespace-pre-wrap break-words [overflow-wrap:anywhere]">{answer.otherText}</p>}
        {nothingLeft && <p>{NO_TEXT}</p>}
      </dd>
    </div>
  )
}

export interface GrillMeAnswersProps {
  readonly card: TurnGrillMeCard
  readonly nameOf: (answeredBy: string) => string
}

export function GrillMeAnswers({ card, nameOf }: GrillMeAnswersProps) {
  const by = card.answeredBy === null ? '' : ` by ${nameOf(card.answeredBy)}`
  return (
    <section aria-label={card.title} className="space-y-3 rounded-xl border border-border bg-card p-4 shadow-sm" data-testid="grill-me-locked">
      <header className="flex items-start gap-2">
        <CheckCircle2 aria-hidden className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
        <div className="min-w-0 flex-1">
          <h3 className="break-words text-sm font-semibold text-foreground">{card.title}</h3>
          <p className="text-xs text-muted-foreground">
            {`Answered${by} `}
            {card.answeredAt && <time dateTime={card.answeredAt} title={formatAbsoluteDate(card.answeredAt)}>{formatRelative(card.answeredAt)}</time>}
          </p>
        </div>
      </header>
      <dl className="space-y-2">
        {card.questions.map((question) => {
          const answer = card.answers.find((given) => given.questionId === question.id)
          return answer ? <Answer key={question.id} question={question} answer={answer} /> : null
        })}
      </dl>
    </section>
  )
}
