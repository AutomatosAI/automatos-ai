'use client'

import { useState } from 'react'
import Link from 'next/link'
import { GitBranch, Plus } from 'lucide-react'

import { EmptyState, ErrorState, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useCanAct } from '@/components/command-center/use-can-act'
import { useWorkflowDrafts, useWorkflowRuns, useWorkflows } from '@/hooks/use-workflows-api'
import { formatRelative } from '@/lib/format-relative'
import { workflowHref } from '@/lib/workflow-links'
import type { Example, WorkflowRow } from '@/types/workflows'
import { DraftRows } from './draft-parts'
import { NewWorkflowDialog } from './new-dialog'
import { WhereTheyAreKept } from './repository'
import { RunRows } from './run-rows'
import { RUN_STATES } from './say'
import { StandingRules } from './standing-rules'

const HEADING = 'text-sm font-semibold text-foreground'
const CARD = 'flex h-full w-full flex-col gap-1 rounded-xl border border-border bg-card p-4 text-left transition-colors hover:border-primary/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'
const GRID = 'grid gap-3 sm:grid-cols-2 xl:grid-cols-3'

function WorkflowCard({ workflow }: { workflow: WorkflowRow }) {
  const { last_run: last, open_runs: open } = workflow
  return (
    <Link href={workflowHref(workflow.id) as any} className={CARD}>
      <span className="break-words text-sm font-medium text-foreground">{workflow.title}</span>
      <span className="text-xs text-muted-foreground">Version {workflow.version}{workflow.waits && ', which waits for a yes'}{open > 0 && `, ${open} running now`}</span>
      <span className="break-words text-xs text-muted-foreground">
        {last ? `Last run: ${last.about}, ${RUN_STATES[last.state].says.toLowerCase()}, ${formatRelative(last.started_at)}` : 'It has not run yet'}
      </span>
    </Link>
  )
}

function Examples({ examples, onPick }: { examples: Example[]; onPick: (example: Example) => void }) {
  return (
    <section className="space-y-2">
      <h3 className={HEADING}>Start from an example</h3>
      <div className={GRID}>
        {examples.map((example) => (
          <button key={example.name} type="button" className={CARD} onClick={() => onPick(example)}>
            <span className="text-sm font-medium text-foreground">{example.title}</span>
            <span className="text-xs text-muted-foreground">{example.for}</span>
          </button>
        ))}
      </div>
    </section>
  )
}

/** The workspace's workflows, with the runs that have waited longest at the top. */
export function WorkflowList() {
  const canAct = useCanAct()
  const { data, isLoading, isError, error, refetch } = useWorkflows()
  const open = useWorkflowRuns('open')
  const drafts = useWorkflowDrafts().data?.drafts ?? []
  // What the new workflow starts from: an example, or nothing.
  const [making, setMaking] = useState<{ from: Example | null } | null>(null)

  if (isLoading) return <LoadingState />
  if (isError || !data) return <ErrorState error={error} onRetry={() => void refetch()} />
  const running = open.data?.runs ?? []
  const mayWrite = canAct && !data.kept_elsewhere
  return (
    <div className="space-y-6">
      {open.isError && <p role="alert" className="text-sm text-destructive">The runs could not be loaded. Try again shortly.</p>}
      {running.length > 0 && (
        <section className="space-y-2">
          <h3 className={HEADING}>Running now, the longest wait first</h3>
          <RunRows runs={running} label="Running now" />
        </section>
      )}
      {drafts.length > 0 && (
        <section className="space-y-2">
          <h3 className={HEADING}>Waiting for you to look at</h3>
          <DraftRows drafts={drafts} />
        </section>
      )}
      {data.workflows.length > 0 ? (
        <section className="space-y-2">
          <div className="flex items-center justify-between gap-2">
            <h3 className={HEADING}>Your workflows</h3>
            {mayWrite && <Button size="sm" variant="outline" onClick={() => setMaking({ from: null })}><Plus className="mr-1 h-4 w-4" aria-hidden="true" />New workflow</Button>}
          </div>
          <div className={GRID}>{data.workflows.map((one) => <WorkflowCard key={one.id} workflow={one} />)}</div>
        </section>
      ) : (
        <EmptyState
          icon={GitBranch} title="No workflows yet"
          description="A workflow takes work through steps, checks and approvals in a fixed order, and waits as long as it has to. Tell Auto what has to happen, and it draws one for you to save."
          action={mayWrite && (
            <div className="flex flex-wrap justify-center gap-2">
              <Button asChild><Link href="/chat">Ask Auto to make one</Link></Button>
              <Button variant="outline" onClick={() => setMaking({ from: null })}>Write its file</Button>
            </div>
          )}
        />
      )}
      <StandingRules />
      <WhereTheyAreKept />
      {mayWrite && <Examples examples={data.examples} onPick={(from) => setMaking({ from })} />}
      {making && <NewWorkflowDialog example={making.from} onClose={() => setMaking(null)} />}
    </div>
  )
}
