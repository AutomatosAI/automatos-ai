'use client'

import { useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { useAnswerCard } from '@/hooks/use-workflows-api'
import { formatRelative } from '@/lib/format-relative'
import type { CardAnswer, RunCard, TicketSaid } from '@/types/workflows'
import { FactForm, isFilled, readAll, type Typed } from './fact-form'
import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { failureOf, sayLength } from './say'
import { StandIn } from './stand-in'
import { Tickets } from './tickets'
import { Values } from './values'

const ASKS: Record<RunCard['sort'], { title: string; good: [CardAnswer, string]; bad: [CardAnswer, string] }> = {
  approval: { title: 'Your approval is needed', good: ['yes', 'Approve'], bad: ['no', 'Refuse and end the run'] },
  work: { title: 'This is yours to do', good: ['done', 'I have done it'], bad: ['no', 'It cannot be done'] },
  ask: { title: 'Did this happen?', good: ['happened', 'Yes, it happened'], bad: ['did_not', 'No, it did not'] },
}

/** Read out once the answer is saved, because the card it was given on is gone by then. */
const SAVED: Record<CardAnswer, string> = {
  yes: 'Your approval is saved', no: 'Your answer is saved', done: 'Saved as done', happened: 'Saved: it happened', did_not: 'Saved: it did not happen',
}

/** What is asked, written by the engine from the workflow's file and never by an agent. */
function Asked({ card }: { card: RunCard }) {
  return (
    <div className="space-y-2 text-sm">
      {card.does && <p className="whitespace-pre-wrap break-words">{card.does}</p>}
      {card.says && !card.gone && <p className="break-words">{card.says}. The other system did not say whether this happened. Look there before you answer.</p>}
      {card.says && card.gone && <p className="break-words">{card.says}. {card.gone}, so do not start this now. Was it already done?</p>}
      {card.error && <p className="break-words text-muted-foreground">Its last error: {card.error}</p>}
      {card.sort === 'approval' && card.covers.length === 0 && <p>It changes nothing outside this workspace.</p>}
      {card.covers.length > 0 && (
        <div>
          <p className="font-medium">A yes allows exactly this{card.valid_for ? `, for ${sayLength(card.valid_for)}` : ''}:</p>
          <ul className="mt-1 list-disc space-y-1 pl-5">
            {card.covers.map((change, at) => (
              <li key={at} className="break-words">
                {change.says}
                {change.does && <p className="whitespace-pre-wrap text-muted-foreground">{change.does}</p>}
                <Values values={change.inputs} className="text-xs" />
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

/** What the steps before it found. It can come from an agent or another system, so it is kept apart from what is asked. */
function FoundBefore({ card }: { card: RunCard }) {
  if (card.found.length === 0) return null
  return (
    <details open className="rounded-lg border border-border bg-background p-3 text-xs">
      <summary className="cursor-pointer text-sm font-medium">What the steps before it found</summary>
      <div className="mt-2 space-y-2">
        {card.found.map((one) => (
          <div key={one.step}>
            <p className="font-medium text-foreground">{one.step}{one.by && `, by ${one.by}`}</p>
            <Values values={one.found} />
          </div>
        ))}
      </div>
    </details>
  )
}

function Answering({ run, card, onSaved }: { run: string; card: RunCard; onSaved: (said: string) => void }) {
  const answer = useAnswerCard(run)
  const reasonId = useId()
  const [typed, setTyped] = useState<Typed>({})
  const [reason, setReason] = useState('')
  const [problem, setProblem] = useState<ErrorNoteText | null>(null)
  const { good, bad } = ASKS[card.sort]

  const say = (said: CardAnswer, values: Record<string, unknown> = {}) =>
    answer.mutateAsync({ card: card.id, answer: said, values, reason: reason.trim() || undefined })
      .then(() => onSaved(SAVED[said]), (error) => setProblem(failureOf(error)))
  const sayGood = () => {
    try {
      say(good[0], readAll(card.gives, typed))
    } catch (error) {
      setProblem(failureOf(error))
    }
  }

  return (
    <div className="space-y-3">
      <FactForm wanted={card.gives} typed={typed} onChange={setTyped} />
      <div className="space-y-1.5">
        <Label htmlFor={reasonId}>A note, if you want to leave one</Label>
        <Textarea id={reasonId} rows={2} maxLength={1000} value={reason} onChange={(event) => setReason(event.target.value)} />
      </div>
      <ErrorNote error={problem} className="text-sm" />
      <div className="flex flex-wrap gap-2">
        <Button disabled={answer.isLoading || !isFilled(card.gives, typed)} onClick={sayGood}>{good[1]}</Button>
        <Button variant="outline" disabled={answer.isLoading} onClick={() => say(bad[0])}>{bad[1]}</Button>
      </div>
    </div>
  )
}

export interface RunCardPanelProps {
  run: string
  card: RunCard
  /** The tickets that the same approval waits for. */
  tickets?: TicketSaid[]
  title: string
  people: Array<{ id: number; name: string }>
  onSaved: (said: string) => void
}

/** One thing the run asks of people. Whoever may not answer it reads who can. */
export function RunCardPanel({ run, card, tickets = [], title, people, onSaved }: RunCardPanelProps) {
  return (
    <section aria-label={title} className="space-y-3 rounded-xl border border-warning bg-card p-4">
      <header>
        <h3 className="text-base font-semibold text-foreground">{card.yours ? ASKS[card.sort].title : 'It waits for someone else'}</h3>
        <p className="text-sm text-muted-foreground">
          {title}. For {card.from}{card.stand_in && `, or ${card.stand_in} in their place`}.{card.still_needed > 1 && ` ${card.still_needed} people still have to answer.`} Asked {formatRelative(card.opened)}.
        </p>
      </header>
      <Asked card={card} />
      {card.sort === 'approval' && tickets.length > 0 && (
        <div className="space-y-1.5 text-sm">
          <p className="font-medium">It also needs {tickets.length === 1 ? 'this ticket' : 'these tickets'} to say yes:</p>
          <Tickets tickets={tickets} />
        </div>
      )}
      <FoundBefore card={card} />
      {card.yours ? <Answering run={run} card={card} onSaved={onSaved} /> : <p className="text-sm text-muted-foreground">{card.why_not}</p>}
      {card.can_name_stand_in && <StandIn run={run} card={card.id} people={people} />}
    </section>
  )
}
