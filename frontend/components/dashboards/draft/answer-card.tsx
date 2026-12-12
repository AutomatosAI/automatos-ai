'use client'

/**
 * PRD-300, the "Tell Auto" bar (A2, A6, A7) — the latest exchange, as the answer card above the bar: the person's
 * words (muted, one line), then Auto's, and what can be done with them:
 * - working: what Auto is doing now;
 * - an open change: the legend of the marks the tiles carry and "Not saved yet", Undo, and Keep on the right;
 * - no change: Auto's words, "Nothing was added" (or, for a new dashboard, that no draft was made), that the
 *   dashboard is as it was where there was one; Dismiss, Edit my sentence, and Open Tools (the note's one action,
 *   kept from the note it replaces);
 * - a failure: the bar's sentence (never reached, or declined by the AI provider with the turn's own sentence under
 *   it), that the sentence is still in the box; Dismiss, Try again;
 * - stopped: "Stopped. Nothing changed."; Dismiss.
 * It is a polite live region: a screen reader hears Auto's sentence and the count of tiles changed.
 */
import type { ReactNode } from 'react'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import type { TileMark } from '@/components/dashboards/tiles/tile-context'
import { AUTO, AUTO_WORKING } from '@/lib/dashboards/labels'
import {
  AS_IT_WAS,
  AUTO_ANSWER,
  DISMISS,
  EDIT_MY_SENTENCE,
  KEEP,
  MARK_CHANGED,
  MARK_LEAVING,
  MARK_NEW,
  NOTHING_SENT,
  NOT_SAVED_YET,
  SENTENCE_STILL_THERE,
  TRY_AGAIN,
  UNDO,
  YOU_SAID,
  tilesTouched,
} from '@/lib/dashboards/labels-tell-auto'
import { cn } from '@/lib/utils'

import { BAR_CONTROL, DOCK_CARD } from './bar-look'
import { OpenToolsLink } from './draft-parts'
import type { Exchange } from './exchanges'

export interface AnswerCardProps {
  readonly exchange: Exchange
  /** What Auto is doing now, while it works. */
  readonly doing: string | null
  /** The marks the open change's tiles carry, for the legend. */
  readonly legend: readonly TileMark[]
  readonly onKeep: () => void
  readonly onUndo: () => void
  readonly onDismiss: () => void
  readonly onTryAgain: () => void
  readonly onEditSentence: () => void
}

const LEGEND: ReadonlyArray<readonly [TileMark, string, string]> = [
  ['changed', MARK_CHANGED, 'bg-accent'],
  ['new', MARK_NEW, 'bg-success'],
  ['leaving', MARK_LEAVING, 'bg-destructive'],
]

function Said({ sentence }: { sentence: string }) {
  return (
    <p className="flex min-w-0 gap-2 text-[12.5px] text-muted-foreground">
      <span className="flex-none font-medium">{YOU_SAID}</span>
      <span className="truncate" data-testid="card-sentence">{sentence}</span>
    </p>
  )
}

function AutoSays({ children }: { children: ReactNode }) {
  return (
    <div className="flex items-start gap-2.5">
      <span aria-hidden className="flex h-6 w-6 flex-none items-center justify-center rounded-full bg-accent text-[11px] font-semibold text-accent-foreground">
        {AUTO.charAt(0)}
      </span>
      <div className="min-w-0 flex-1 text-foreground">
        <span className="sr-only">{AUTO}: </span>
        {children}
      </div>
    </div>
  )
}

function Legend({ marks }: { marks: readonly TileMark[] }) {
  return (
    <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12px] text-muted-foreground">
      {LEGEND.filter(([mark]) => marks.includes(mark)).map(([mark, words, dot]) => (
        <span key={mark} className="inline-flex items-center gap-1.5">
          <span aria-hidden className={cn('h-2 w-2 rounded-full', dot)} />
          {words}
        </span>
      ))}
      <span>{NOT_SAVED_YET}</span>
    </p>
  )
}

function Actions({ children }: { children: ReactNode }) {
  return <div className="flex flex-wrap items-center justify-end gap-2">{children}</div>
}

function Body(props: AnswerCardProps) {
  const { exchange, doing } = props
  const lines = [exchange.words, exchange.after].filter((line): line is string => line !== null && line !== '')
  if (exchange.fate === 'working') {
    return (
      <AutoSays>
        <span className="inline-flex items-center gap-2" data-testid="working-line">
          <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin text-muted-foreground" />
          {doing ?? AUTO_WORKING}
        </span>
      </AutoSays>
    )
  }
  return (
    <AutoSays>
      {lines.map((line) => (
        <p key={line} className="whitespace-pre-line">{line}</p>
      ))}
      {exchange.fate === 'open' && <span className="sr-only">{tilesTouched(exchange.touched)}</span>}
      {exchange.fate === 'no_change' && exchange.beforeDocument !== null && <p className="text-muted-foreground">{AS_IT_WAS}</p>}
      {exchange.fate === 'failed' && <p className="text-muted-foreground">{`${SENTENCE_STILL_THERE} ${NOTHING_SENT}`}</p>}
    </AutoSays>
  )
}

function CardActions(props: AnswerCardProps) {
  const { exchange, onKeep, onUndo, onDismiss, onTryAgain, onEditSentence } = props
  const dismiss = <Button type="button" variant="ghost" className={BAR_CONTROL} onClick={onDismiss}>{DISMISS}</Button>
  if (exchange.fate === 'open') {
    return (
      <Actions>
        <Button type="button" variant="outline" className={BAR_CONTROL} onClick={onUndo}>{UNDO}</Button>
        <Button type="button" className={cn(BAR_CONTROL, 'bg-accent text-accent-foreground hover:bg-accent/90')} onClick={onKeep}>{KEEP}</Button>
      </Actions>
    )
  }
  if (exchange.fate === 'no_change') {
    return <Actions><OpenToolsLink />{dismiss}<Button type="button" variant="outline" className={BAR_CONTROL} onClick={onEditSentence}>{EDIT_MY_SENTENCE}</Button></Actions>
  }
  if (exchange.fate === 'failed') {
    return <Actions>{dismiss}<Button type="button" variant="outline" className={BAR_CONTROL} onClick={onTryAgain}>{TRY_AGAIN}</Button></Actions>
  }
  return exchange.fate === 'stopped' ? <Actions>{dismiss}</Actions> : null
}

export function AnswerCard(props: AnswerCardProps) {
  const { exchange, legend } = props
  return (
    <div
      role="region"
      aria-live="polite"
      aria-label={AUTO_ANSWER}
      data-fate={exchange.fate}
      className={cn(DOCK_CARD, 'flex flex-col gap-2.5', exchange.fate === 'failed' && 'border-destructive/40 bg-destructive/10')}
      data-testid="answer-card"
    >
      <Said sentence={exchange.sentence} />
      <Body {...props} />
      {exchange.fate === 'open' && <Legend marks={legend} />}
      <CardActions {...props} />
    </div>
  )
}
