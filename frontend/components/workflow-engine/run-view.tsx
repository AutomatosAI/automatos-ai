'use client'

import { useState } from 'react'
import Link from 'next/link'

import { ErrorState, LoadingState, StatusBadge } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { STATES } from '@/components/workflow-map/looks'
import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import { useTakeBack, useWorkflowRun } from '@/hooks/use-workflows-api'
import { formatRelative } from '@/lib/format-relative'
import { workflowHref } from '@/lib/workflow-links'
import type { CardKind, RepeatAttempt, RunStep, Value, WorkflowRun } from '@/types/workflows'
import { BackToWorkflows } from './back'
import { RunCardPanel } from './run-card'
import { RunControls } from './run-controls'
import { ENGINE, failureOf, NOBODY_CAN, RUN_STATES, sayTime, sayWhoStarted } from './say'
import { Items } from './step-items'
import { Tickets } from './tickets'
import { Values } from './values'

function Approvals({ step, run }: { step: RunStep; run: string }) {
  const takeBack = useTakeBack(run)
  return (
    <>
      {step.approvals.map((yes) => (
        <div key={yes.card} className="space-y-1">
          <p>{yes.by} said yes, {sayTime(yes.at)}{yes.reason && `: ${yes.reason}`}</p>
          {yes.taken_back && <p className="font-medium text-foreground">Taken back by {yes.taken_back.by}, {sayTime(yes.taken_back.at)}</p>}
          {yes.can_take_back && <Button size="sm" variant="outline" disabled={takeBack.isLoading} onClick={() => takeBack.mutate(yes.card)}>Take this yes back</Button>}
        </div>
      ))}
      {takeBack.isError && <p role="alert" className="text-destructive">{failureOf(takeBack.error)}</p>}
    </>
  )
}

function repeatMetaOf(step: RunStep): { attempt?: number; maxAttempts?: number; attempts: RepeatAttempt[] } {
  const src = step.repeat ?? step
  const attempts = Array.isArray(src.attempts)
    ? src.attempts
    : Array.isArray(step.attempts)
      ? step.attempts
      : Array.isArray(step.answer?.attempts)
        ? step.answer?.attempts ?? []
        : []
  const maxAttempts = typeof src.max_attempts === 'number'
    ? src.max_attempts
    : typeof step.max_attempts === 'number'
      ? step.max_attempts
      : typeof step.answer?.max_attempts === 'number'
        ? step.answer.max_attempts
        : undefined
  const attempt = typeof src.attempt === 'number'
    ? src.attempt
    : typeof step.attempt === 'number'
      ? step.attempt
      : typeof step.answer?.attempt === 'number'
        ? step.answer.attempt
        : attempts.length > 0
          ? attempts[attempts.length - 1].attempt
          : undefined
  return { attempt, maxAttempts, attempts }
}

function normalizeAttemptSteps(steps: RepeatAttempt['steps']): Array<{ id?: string; step?: string; title?: string; state?: string | null; error?: string | null }> {
  if (!steps) return []
  if (Array.isArray(steps)) return steps
  return Object.entries(steps).map(([id, inner]) => ({ id, ...inner }))
}

/** Live attempt progress badge and collapsible attempt history for bounded `repeat` steps. */
function RepeatHistory({ step }: { step: RunStep }) {
  if (step.state === 'off') return null
  const { attempt, maxAttempts, attempts } = repeatMetaOf(step)
  if ((attempt === undefined || attempt === 0) && attempts.length === 0) return null
  const progressLabel = attempt !== undefined && maxAttempts !== undefined
    ? `Attempt ${attempt} / ${maxAttempts}`
    : attempt !== undefined
      ? `Attempt ${attempt}`
      : `${attempts.length} attempt${attempts.length === 1 ? '' : 's'}`
  const hasError = Boolean(step.error) || step.state === 'failed' || attempts.some((entry) => Boolean(entry.error) || entry.state === 'failed')
  return (
    <div className="space-y-1">
      <span className="inline-flex items-center rounded-full bg-warning/15 px-2 py-0.5 text-[11px] font-medium text-foreground">
        {progressLabel}
      </span>
      {attempts.length > 0 && (
        <details open={hasError && step.state === 'failed'}>
          <summary className="cursor-pointer text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
            Attempt history ({attempts.length})
          </summary>
          <ul
            tabIndex={0}
            aria-label="Attempt history"
            className="mt-1 max-h-60 space-y-1 overflow-y-auto focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {attempts.map((entry, idx) => (
              <li key={`${entry.attempt}-${idx}`} className="rounded-md bg-muted/50 px-2 py-1 text-muted-foreground">
                <div className="flex items-center justify-between gap-2 text-foreground">
                  <span className="font-medium">Attempt {entry.attempt}</span>
                  <span>{entry.state}</span>
                </div>
                {entry.error && <p className="mt-0.5 break-words text-destructive">{entry.error}</p>}
                {(() => {
                  const innerSteps = normalizeAttemptSteps(entry.steps)
                  if (innerSteps.length === 0) return null
                  return (
                    <ul className="mt-1 space-y-0.5 pl-3">
                      {innerSteps.map((inner, innerIdx) => (
                        <li key={inner.id ?? inner.step ?? innerIdx} className="break-words">
                          <span className="text-foreground">{inner.title ?? inner.id ?? inner.step ?? `Step ${innerIdx + 1}`}</span>
                          {inner.state && `: ${inner.state}`}
                          {inner.error && ` — ${inner.error}`}
                        </li>
                      ))}
                    </ul>
                  )
                })()}
              </li>
            ))}
          </ul>
        </details>
      )}
    </div>
  )
}

function TransformOutput({ step }: { step: RunStep }) {
  const entries: Value[] = step.found.length > 0
    ? step.found
    : step.outputs
      ? Object.entries(step.outputs).map(([label, value]) => ({ label, value }))
      : []
  if (entries.length === 0) return null
  const preview = step.outputs ?? Object.fromEntries(entries.map((entry) => [entry.label, entry.value]))
  return (
    <div className="space-y-1">
      <p className="text-[11px] font-medium text-muted-foreground">Transform output</p>
      <pre
        tabIndex={0}
        aria-label="Transform output"
        className="max-h-48 overflow-auto rounded-md bg-muted/60 p-2 font-mono text-[11px] text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      >
        {JSON.stringify(preview, null, 2)}
      </pre>
    </div>
  )
}

/** The foot of a step's card in a run: who did it, what it found, and what it waits for. */
function StepFoot({ step, run, kind }: { step: RunStep | undefined; run: string; kind?: CardKind }) {
  if (!step?.state) return null
  const isTransform = kind === 'transform'
  const isRepeat = kind === 'repeat' || Boolean(step.repeat) || step.attempt !== undefined || (step.attempts?.length ?? 0) > 0 || (step.answer?.attempts?.length ?? 0) > 0
  return (
    <div className="mt-2 space-y-1.5 border-t border-border pt-2 text-xs empty:hidden">
      {step.why && <p className="font-medium text-foreground">{step.why}{step.since && `, since ${formatRelative(step.since)}`}</p>}
      {step.state === 'working' && !step.why && step.began && <p className="text-muted-foreground">Started {formatRelative(step.began)}</p>}
      {step.stuck && <p className="font-medium text-foreground">{NOBODY_CAN}</p>}
      {step.error && <p className="break-words text-foreground">Its last error: {step.error}</p>}
      {step.by && step.state === 'done' && <p className="text-muted-foreground">Done by {step.by}{step.ended && `, ${sayTime(step.ended)}`}</p>}
      {isRepeat && <RepeatHistory step={step} />}
      {isTransform ? <TransformOutput step={step} /> : <Values values={step.found} />}
      <Items items={step.items} />
      <Tickets tickets={step.tickets} />
      <Approvals step={step} run={run} />
    </div>
  )
}

/** A run that ended early may leave something behind, which somebody may have to look at. */
function LeftBehind({ run }: { run: WorkflowRun }) {
  if (!run.ended_at || run.state === 'finished' || run.changed.length === 0) return null
  return (
    <div className="text-sm text-foreground">
      <p className="font-medium">Outside this workspace, this stays as it is:</p>
      <ul className="list-disc pl-5">{run.changed.map((one) => <li key={one} className="break-words">{one}</li>)}</ul>
    </div>
  )
}

function Head({ run }: { run: WorkflowRun }) {
  const { says, status } = RUN_STATES[run.state]
  const broken = run.waits.find((wait) => wait.step === ENGINE)
  return (
    <header className="flex flex-wrap items-start justify-between gap-3">
      <div className="min-w-0 space-y-1">
        <h2 className="break-words text-xl font-semibold text-foreground">{run.title}: {run.about}</h2>
        <p className="flex flex-wrap items-center gap-2 text-sm text-muted-foreground">
          <StatusBadge status={status}>{says}</StatusBadge>
          <span>{sayWhoStarted(run)}, {sayTime(run.started_at)}, on{' '}
            <Link className="underline underline-offset-2 hover:text-foreground" href={workflowHref(run.definition_id) as any}>version {run.version}</Link>
            {run.version !== run.latest_version && `. The latest is ${run.latest_version}`}
          </span>
        </p>
        {run.outcome && <p className="break-words text-sm text-foreground">{run.outcome === says ? 'Ended' : run.outcome}{run.ended_at && `, ${sayTime(run.ended_at)}`}</p>}
        {run.paused_because && <p className="break-words text-sm text-foreground">{run.paused_because}</p>}
        {broken && <p role="alert" className="break-words text-sm text-destructive">{broken.why}, since {formatRelative(broken.since)}</p>}
        <LeftBehind run={run} />
        <Values values={run.facts} className="text-sm" />
      </div>
      <RunControls run={run} />
    </header>
  )
}

/** One run: what it needs from people first, then every step on the workflow's own picture. */
export function RunView({ id }: { id: string }) {
  const { data: run, isLoading, error, refetch } = useWorkflowRun(id)
  const [saved, setSaved] = useState('')
  if (isLoading) return <LoadingState />
  if (!run) return <><BackToWorkflows /><ErrorState error={error} onRetry={() => void refetch()} /></>
  const titles = Object.fromEntries(run.picture.cards.map((card) => [card.id, card.title]))
  const mineFirst = [...run.cards].sort((one, other) => Number(other.yours) - Number(one.yours))
  return (
    <div className="space-y-5">
      <BackToWorkflows />
      <Head run={run} />
      <p role="status" className="sr-only">{saved}</p>
      {mineFirst.map((card) => <RunCardPanel key={card.id} run={id} card={card} tickets={run.steps[card.step]?.tickets} title={titles[card.step]} people={run.people} onSaved={setSaved} />)}
      <WorkflowMap picture={run.picture} look={(card) => STATES[run.steps[card.id]?.state ?? 'ahead']} under={(card) => <StepFoot step={run.steps[card.id]} run={id} kind={card.kind} />} />
    </div>
  )
}
