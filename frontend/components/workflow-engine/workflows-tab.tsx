'use client'

/** PRD-320 US-107: the Workflows tab of Assignments, in both styles. The address says what is open: the list, a workflow, a change that waits to be saved, or a run. */
import { useSearchParams } from 'next/navigation'

import { useWorkflows } from '@/hooks/use-workflows-api'
import { DRAFT_PARAM, RUN_PARAM, WORKFLOW_PARAM } from '@/lib/workflow-links'
import { DraftView } from './draft-view'
import { RunView } from './run-view'
import { WorkflowList } from './workflow-list'
import { WorkflowView } from './workflow-view'

export function WorkflowsTab() {
  const address = useSearchParams()
  const run = address?.get(RUN_PARAM)
  const draft = address?.get(DRAFT_PARAM)
  const workflow = address?.get(WORKFLOW_PARAM)
  const onlyLooking = useWorkflows().data?.only_looking
  return (
    <div className="space-y-4">
      {onlyLooking && <p role="note" className="rounded-lg border border-border bg-muted/40 p-3 text-sm text-foreground">You can look, but not save, start or approve. {onlyLooking}</p>}
      {run ? <RunView key={run} id={run} /> : draft ? <DraftView key={draft} id={draft} /> : workflow ? <WorkflowView key={workflow} id={workflow} /> : <WorkflowList />}
    </div>
  )
}
