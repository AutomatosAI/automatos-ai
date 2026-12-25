/** PRD-320: where workflows and their runs open: the Workflows tab of Assignments. */

export const WORKFLOWS_HREF = '/assignments?tab=workflows'
export const WORKFLOW_PARAM = 'workflow'
export const RUN_PARAM = 'run'
export const DRAFT_PARAM = 'draft'

export const workflowHref = (id: string) => `${WORKFLOWS_HREF}&${WORKFLOW_PARAM}=${encodeURIComponent(id)}`
export const workflowDraftHref = (id: string) => `${WORKFLOWS_HREF}&${DRAFT_PARAM}=${encodeURIComponent(id)}`
export const workflowRunHref = (id: string) => `${WORKFLOWS_HREF}&${RUN_PARAM}=${encodeURIComponent(id)}`

/** The run of the workflow that carries a Mission, by the Mission's own config, or null for any other Mission. */
export function workflowRunOf(mission: { config?: Record<string, unknown> | null }): string | null {
  const mark = mission.config?.workflow
  const run = mark && typeof mark === 'object' ? (mark as { run?: unknown }).run : null
  return typeof run === 'string' ? run : null
}
