'use client'

/**
 * PRD-316 §4, §7 — one change on its ticket: what was asked for, where it stands, the exact change to read, and the
 * way to answer it. The change opens by itself when it waits for this person's signature.
 */
import { useState } from 'react'
import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react'
import { toast } from 'sonner'

import { CARD_ACTION_BUTTON, CARD_ACTION_ICON, CardActions } from '@/components/command-center/card-actions'
import { useCanAct, useCanAnswer } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { hasEnded, useAskForChange } from '@/hooks/use-changes'
import type { ChangeSummary } from '@/lib/api/changes'
import { visible } from '@/lib/changes/visible'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { cn } from '@/lib/utils'

import { ChangeReading } from './change-reading'
import { DeclineButton } from './decline-button'
import {
  ASKED_AGAIN, DRAFT_AGAIN, HIDE_IT, READ_IT, canDraftAgain, executorProblem, executorSaid, historyWord, standingWords, stateWord, toneOf,
  whenWords,
} from './words'
import type { Tone } from './words'

const TONES: Readonly<Record<Tone, string>> = {
  info: 'border-info/50 bg-info/15', warning: 'border-warning/80 bg-warning/30', success: 'border-success/50 bg-success/15',
  destructive: 'border-destructive/55 bg-destructive/15', resting: 'border-border bg-secondary',
}
/** An approver may still answer these: a drafted change is answered under what it says (`ChangeReading`). */
const TAKE_BACK_FROM = ['requested', 'signed']

function Head({ change }: { readonly change: ChangeSummary }) {
  const { asked, asked_by: by, created_at: at, state } = change
  const values = Object.entries(asked.params).map(([name, value]) => `${name}: ${value}`).join(', ')
  return (
    <div className="flex items-start justify-between gap-2">
      <div className="min-w-0">
        <p className="m-0 break-words text-sm font-medium">{visible(`${asked.template} on ${asked.resource}`)}</p>
        {values && <p className="m-0 mt-0.5 break-words text-xs text-muted-foreground">{visible(values)}</p>}
        <p className="m-0 mt-0.5 text-xs text-muted-foreground">{`Asked for by ${by.agent ?? by.person ?? 'someone'}, ${whenWords(at)}`}</p>
      </div>
      <span data-testid="change-state" className={cn('shrink-0 rounded-full border px-2 py-0.5 text-[11px] font-medium', TONES[toneOf(state)])}>
        {stateWord(state)}
      </span>
    </div>
  )
}

function Standing({ change }: { readonly change: ChangeSummary }) {
  const stuck = hasEnded(change.state) ? null : executorProblem(change.executor)
  const said = executorSaid(change)
  return (
    <div className="space-y-1 text-sm">
      <p className="m-0">{standingWords(change)}</p>
      {said && <p className="m-0 break-words text-xs text-muted-foreground">{visible(said)}</p>}
      {stuck && <p role="status" className="m-0 rounded border border-warning/80 bg-warning/30 px-2 py-1 text-xs">{stuck}</p>}
    </div>
  )
}

function History({ change }: { readonly change: ChangeSummary }) {
  return (
    <details className="text-xs">
      <summary className="cursor-pointer text-muted-foreground">What happened</summary>
      <ol className="m-0 mt-1.5 list-none space-y-1 p-0">
        {change.history.map((step, index) => (
          <li key={index} className="break-words">
            <span className="text-muted-foreground">{whenWords(step.at)} </span>
            {historyWord(step.state)}{step.name && ` by ${step.name}`}{step.detail && `: ${visible(step.detail)}`}
          </li>
        ))}
      </ol>
    </details>
  )
}

function DraftAgain({ change }: { readonly change: ChangeSummary }) {
  const ask = useAskForChange()
  const again = async () => {
    const { template, params, resource, paths, pass_if, window_seconds, blast_radius } = change.asked
    if (change.task_id === null) return
    try {
      await ask.mutateAsync({ task_id: change.task_id, executor_id: change.executor.id, template, params, resource, paths, pass_if, window_seconds, blast_radius })
      toast.success(ASKED_AGAIN)
    } catch (error) {
      toast.error(themeErrorMessage(error))
    }
  }
  return (
    <Button size="sm" variant="outline" disabled={ask.isLoading} onClick={() => void again()} className={CARD_ACTION_BUTTON}>
      <RotateCcw className={CARD_ACTION_ICON} /> {DRAFT_AGAIN}
    </Button>
  )
}

export interface ChangeCardProps {
  readonly change: ChangeSummary
  /** Open the change at once, whatever its state: this is the one a link named. */
  readonly opened?: boolean
}

export function ChangeCard({ change, opened = false }: ChangeCardProps) {
  const canAct = useCanAct()
  const canDecide = useCanAnswer({ answered_by_approvers: true })
  const [choice, setChoice] = useState<boolean | null>(null)
  const written = change.hash !== null
  const open = written && (choice ?? (opened || (canDecide && change.state === 'drafted')))
  const Chevron = open ? ChevronDown : ChevronRight
  return (
    <article className="flex flex-col gap-3 rounded border border-border bg-background/50 p-3" data-testid="change-card" data-state={change.state}>
      <Head change={change} />
      <Standing change={change} />
      {written && (
        <Button size="sm" variant="ghost" aria-expanded={open} onClick={() => setChoice(!open)} className={cn(CARD_ACTION_BUTTON, '-ml-3 self-start')}>
          <Chevron className={CARD_ACTION_ICON} /> {open ? HIDE_IT : READ_IT}
        </Button>
      )}
      {open && <ChangeReading changeId={change.id} />}
      <History change={change} />
      {canDecide && TAKE_BACK_FROM.includes(change.state) && <CardActions><DeclineButton change={change} /></CardActions>}
      {canAct && canDraftAgain(change) && change.task_id !== null && <CardActions><DraftAgain change={change} /></CardActions>}
    </article>
  )
}
