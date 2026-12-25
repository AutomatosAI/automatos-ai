import { workflowRunOf } from '@/lib/workflow-links'

/** Beside a Mission's name in a list, when a workflow made it. */
export function WorkflowMark({ mission }: { mission: { config?: Record<string, unknown> | null } }) {
  if (!workflowRunOf(mission)) return null
  return <span className="mr-1.5 rounded bg-primary/10 px-1.5 py-0.5 align-middle text-[10px] font-medium text-foreground">Workflow</span>
}
