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
import type { RunStep, WorkflowRun } from '@/types/workflows'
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

/** The foot of a step's card in a run: who did it, what it found, and what it waits for. */
function StepFoot({ step, run }: { step: RunStep | undefined; run: string }) {
  if (!step?.state) return null
  return (
    <div className="mt-2 space-y-1.5 border-t border-border pt-2 text-xs empty:hidden">
      {step.why && <p className="font-medium text-foreground">{step.why}{step.since && `, since ${formatRelative(step.since)}`}</p>}
      {step.state === 'working' && !step.why && step.began && <p className="text-muted-foreground">Started {formatRelative(step.began)}</p>}
      {step.stuck && <p className="font-medium text-foreground">{NOBODY_CAN}</p>}
      {step.error && <p className="break-words text-foreground">Its last error: {step.error}</p>}
      {step.by && step.state === 'done' && <p className="text-muted-foreground">Done by {step.by}{step.ended && `, ${sayTime(step.ended)}`}</p>}
      <Values values={step.found} />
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
      <WorkflowMap picture={run.picture} look={(card) => STATES[run.steps[card.id]?.state ?? 'ahead']} under={(card) => <StepFoot step={run.steps[card.id]} run={id} />} />
    </div>
  )
}
