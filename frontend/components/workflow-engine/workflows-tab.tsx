'use client'

/** PRD-320 US-107: the Workflows tab of Assignments, in both styles. The address says what is open: the list, a workflow or a run. */
import { useSearchParams } from 'next/navigation'

import { RUN_PARAM, WORKFLOW_PARAM } from '@/lib/workflow-links'
import { RunView } from './run-view'
import { WorkflowList } from './workflow-list'
import { WorkflowView } from './workflow-view'

export function WorkflowsTab() {
  const address = useSearchParams()
  const run = address?.get(RUN_PARAM)
  const workflow = address?.get(WORKFLOW_PARAM)
  if (run) return <RunView key={run} id={run} />
  return workflow ? <WorkflowView key={workflow} id={workflow} /> : <WorkflowList />
}
