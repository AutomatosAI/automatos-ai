'use client'

/**
 * PRD-320 US-204 and US-208: under Auto's reply, a workflow it drafted or the form that starts one.
 *
 * The reply carries an id only. What changes, and what asks for less, is read from the server when the card is drawn, so it is
 * never in a model's words. Auto cannot save or start: these are the person's buttons.
 */
import { useState } from 'react'
import Link from 'next/link'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { lookOfChange } from '@/components/workflow-map/looks'
import { WorkflowMap } from '@/components/workflow-map/workflow-map'
import { useWorkflow, useWorkflowDraft, useWorkflowRuns } from '@/hooks/use-workflows-api'
import { workflowDraftHref, workflowHref, workflowRunHref } from '@/lib/workflow-links'
import type { TurnWorkflowCard } from '@/types'
import type { Draft, Workflow, WorkflowRunRow } from '@/types/workflows'
import { ErrorDetails } from '@/components/shared'
import { Changes, DraftEnd, HowItStarts, Warnings } from './draft-parts'
import { failureOf } from './say'
import { StartForm } from './start-form'

const CARD = 'space-y-3 rounded-xl border border-border bg-card p-4 text-left'
const TITLE = 'min-w-0 break-words text-sm font-semibold text-foreground'
/** How many changes a card lists before it says how many more there are. */
const MOST_CHANGES = 5
const MOST_RUNS = 3

function DraftCard({ draft }: { draft: Draft }) {
  const [drawn, setDrawn] = useState(!draft.definition_id)  // a new workflow has no list of changes, so it opens on its picture
  return (
    <section aria-label={`Workflow: ${draft.title}`} className={CARD}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h4 className={TITLE}>{draft.definition_id ? `A change to “${draft.title}”` : `A new workflow: “${draft.title}”`}</h4>
        <Button asChild size="sm" variant="outline"><Link href={workflowDraftHref(draft.id) as any}>Open</Link></Button>
      </div>
      <Warnings draft={draft} />
      <HowItStarts picture={draft.picture} />
      {draft.changes.length > 0 && <Changes changes={draft.changes} most={MOST_CHANGES} />}
      <Button size="sm" variant="ghost" aria-expanded={drawn} onClick={() => setDrawn(!drawn)}>
        {drawn ? 'Hide the picture' : `See the picture (${draft.picture.cards.length} steps)`}
      </Button>
      {drawn && <div className="max-h-[28rem] overflow-y-auto rounded-lg bg-background p-3"><WorkflowMap picture={draft.picture} look={(card) => lookOfChange(card.state)} /></div>}
      <DraftEnd draft={draft} />
    </section>
  )
}

/** What a run with these facts is about, as the server says it. Nothing while a fact that it names is not known. */
function aboutOf(workflow: Workflow, facts: Record<string, unknown>): string | null {
  const head = workflow.runs_head ?? workflow.picture.head
  const byLabel = Object.fromEntries(head.facts.map(({ name, label }) => [label, facts[name]]))
  const parts = head.about.map((part) => (part.fact ? byLabel[part.fact] : part.text))
  return parts.every((part) => ['string', 'number'].includes(typeof part)) ? parts.join('') : null
}

/** The runs that this form may have started, or that someone else did: each open one, and the ended ones about the same thing. */
function useRunsBefore(workflow: Workflow, facts: Record<string, unknown>): WorkflowRunRow[] | undefined {
  const [open, ended] = [useWorkflowRuns('open', workflow.id), useWorkflowRuns('ended', workflow.id)]
  const about = aboutOf(workflow, facts)
  if (open.isLoading || ended.isLoading) return undefined
  const over = ended.data?.runs ?? []  // the latest first
  return [...(open.data?.runs ?? []), ...(about === null ? over.slice(0, 1) : over.filter((run) => run.about === about))]
}

function Before({ runs, onAgain }: { runs: WorkflowRunRow[]; onAgain?: () => void }) {
  return (
    <div className="space-y-2 text-sm text-muted-foreground">
      <ul aria-label="Started before" className="space-y-1">
        {runs.slice(0, MOST_RUNS).map((run) => (
          <li key={run.id}>
            {run.ended_at ? 'Ended' : 'Started'} for {run.about}. <Link href={workflowRunHref(run.id) as any} className="font-medium text-foreground underline underline-offset-2">{run.ended_at ? 'Look at it' : 'Follow it'}</Link>
          </li>
        ))}
        {runs.length > MOST_RUNS && <li>And {runs.length - MOST_RUNS} more.</li>}
      </ul>
      {onAgain && <Button size="sm" variant="outline" onClick={onAgain}>Start another</Button>}
    </div>
  )
}

/** That a start runs an older version than the one that was saved last. */
export function RunsAnOlderOne({ workflow: { runs_version: runs, latest_version: latest } }: { workflow: Workflow }) {
  return runs === null || runs === latest ? null : (
    <p className="text-sm text-muted-foreground">This runs version {runs}. Version {latest} is not used yet: it waits for a yes.</p>
  )
}

function StartCard({ workflow, facts }: { workflow: Workflow; facts: Record<string, unknown> }) {
  const canAct = useCanAct()
  const [again, setAgain] = useState(false)
  const before = useRunsBefore(workflow, facts)
  const [run, setRun] = useState<WorkflowRunRow | null>(null)
  const may = canAct && !workflow.archived
  if (!before) return <NotHere error={null} />
  return (
    <section aria-label={`Start: ${workflow.title}`} className={CARD}>
      <h4 className={TITLE}>Start <Link href={workflowHref(workflow.id) as any} className="underline underline-offset-2">“{workflow.title}”</Link></h4>
      {run ? (
        <p role="status" className="text-sm text-muted-foreground">
          Started for {run.about}. <Link href={workflowRunHref(run.id) as any} className="font-medium text-foreground underline underline-offset-2">Follow it</Link>
        </p>
      ) : workflow.archived ? <p className="text-sm text-muted-foreground">It is archived. Restore it to start it.</p>
        : !workflow.runs_version ? <p className="text-sm text-muted-foreground">It cannot run yet. Its page says who has to look at it first.</p>
        : before.length > 0 && !again ? <Before runs={before} onAgain={may ? () => setAgain(true) : undefined} />
        : canAct ? <><RunsAnOlderOne workflow={workflow} /><StartForm workflow={workflow} given={facts} onStarted={setRun} /></>
          : <p className="text-sm text-muted-foreground">Someone who may start workflows can start it.</p>}
    </section>
  )
}

/** What a read says until its answer is here. */
function NotHere({ error }: { error: unknown }) {
  const failed = failureOf(error)
  return (
    <section className={CARD}>
      <p role={failed ? 'alert' : 'status'} className="text-sm text-muted-foreground">{failed?.message ?? 'Loading the workflow…'}</p>
      <ErrorDetails details={failed?.details} />
    </section>
  )
}

function OfDraft({ id }: { id: string }) {
  const { data, error } = useWorkflowDraft(id)
  return data ? <DraftCard draft={data} /> : <NotHere error={error} />
}

function OfStart({ id, facts }: { id: string; facts: Record<string, unknown> }) {
  const { data, error } = useWorkflow(id)
  return data ? <StartCard workflow={data} facts={facts} /> : <NotHere error={error} />
}

export function WorkflowChatCard({ card }: { card: TurnWorkflowCard }) {
  return card.kind === 'draft' ? <OfDraft key={card.id} id={card.id} /> : <OfStart key={card.id} id={card.id} facts={card.facts} />
}
