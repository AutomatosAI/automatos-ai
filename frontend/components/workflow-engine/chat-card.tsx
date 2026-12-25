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
import { useWorkflow, useWorkflowDraft } from '@/hooks/use-workflows-api'
import { workflowDraftHref, workflowHref, workflowRunHref } from '@/lib/workflow-links'
import type { TurnWorkflowCard } from '@/types'
import type { Draft, Workflow, WorkflowRunRow } from '@/types/workflows'
import { Changes, DraftEnd, Warnings } from './draft-parts'
import { failureOf } from './say'
import { StartForm } from './start-form'

const CARD = 'space-y-3 rounded-xl border border-border bg-card p-4 text-left'
const TITLE = 'min-w-0 break-words text-sm font-semibold text-foreground'
/** How many changes a card lists before it says how many more there are. */
const MOST_CHANGES = 5

function DraftCard({ draft }: { draft: Draft }) {
  const [drawn, setDrawn] = useState(false)
  return (
    <section aria-label={`Workflow: ${draft.title}`} className={CARD}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <h4 className={TITLE}>{draft.definition_id ? `A change to “${draft.title}”` : `A new workflow: “${draft.title}”`}</h4>
        <Button asChild size="sm" variant="outline"><Link href={workflowDraftHref(draft.id) as any}>Open</Link></Button>
      </div>
      <Warnings warnings={draft.warnings} />
      {draft.changes.length > 0 && <Changes changes={draft.changes} most={MOST_CHANGES} />}
      <Button size="sm" variant="ghost" aria-expanded={drawn} onClick={() => setDrawn(!drawn)}>
        {drawn ? 'Hide the picture' : `See the picture (${draft.picture.cards.length} steps)`}
      </Button>
      {drawn && <div className="max-h-[28rem] overflow-y-auto rounded-lg bg-background p-3"><WorkflowMap picture={draft.picture} look={(card) => lookOfChange(card.state)} /></div>}
      <DraftEnd draft={draft} />
    </section>
  )
}

function StartCard({ workflow, facts }: { workflow: Workflow; facts: Record<string, unknown> }) {
  const canAct = useCanAct()
  const [run, setRun] = useState<WorkflowRunRow | null>(null)
  return (
    <section aria-label={`Start: ${workflow.title}`} className={CARD}>
      <h4 className={TITLE}>Start <Link href={workflowHref(workflow.id) as any} className="underline underline-offset-2">“{workflow.title}”</Link></h4>
      {run ? (
        <p role="status" className="text-sm text-muted-foreground">
          Started for {run.about}. <Link href={workflowRunHref(run.id) as any} className="font-medium text-foreground underline underline-offset-2">Follow it</Link>
        </p>
      ) : workflow.archived ? <p className="text-sm text-muted-foreground">It is archived. Restore it to start it.</p>
        : canAct ? <StartForm workflow={workflow} given={facts} onStarted={setRun} />
          : <p className="text-sm text-muted-foreground">Someone who may start workflows can start it.</p>}
    </section>
  )
}

/** What a read says until its answer is here. */
function NotHere({ error }: { error: unknown }) {
  return <section className={CARD}><p role={error ? 'alert' : 'status'} className="text-sm text-muted-foreground">{error ? failureOf(error) : 'Loading the workflow…'}</p></section>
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
