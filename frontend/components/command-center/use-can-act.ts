'use client'

/**
 * PRD-292 §4.10 (US-208, D11) — whether the person may change anything on the Command Center: false for a workspace
 * viewer, true otherwise. A viewer gets every section; the controls that change something (a board card's drag,
 * Cancel, the answer box, the grant buttons, Create Task) are not drawn.
 *
 * The rule is the workspace's own `canEdit` (PRD-195; `components/workspace-provider.tsx`), the one the agent page reads
 * (`components/agents/page/agent-page-frame.tsx`) and the theme SDK's `useRole().canEdit` hands a theme. No second
 * role rule is written here.
 *
 * While the workspace is loading the answer is false: no control is drawn until the role is known, so a viewer never
 * sees one flash. Outside the workspace provider (an isolated mount) it is true, as `useRole` answers there.
 */
import { useWorkspaceOptional } from '@/components/workspace-provider'
import type { RetryTarget } from '@/components/proactive/use-row-retry'

/**
 * What a viewer's board card hands RowStatusLabel: a target that names nothing Try again could run, so the label draws
 * no Try again (`canRetry` in components/proactive/use-row-retry.ts) and still says where the ticket stands.
 */
export const NO_RETRY: RetryTarget = Object.freeze({})

export function useCanAct(): boolean {
  const workspace = useWorkspaceOptional()
  // Only the first load hides controls: a re-fetch of a known workspace keeps them, so a drag is never cut short.
  if (workspace?.isLoading === true && !workspace.workspace) return false
  return workspace?.canEdit ?? true
}

/** The roles that decide approvals (the server's `WORKSPACE_ANSWERER_ROLES`, PRD-266 D16). */
const APPROVAL_DECIDER_ROLES: readonly string[] = ['owner', 'admin', 'editor']

/**
 * Whether the person may answer the question card `q` (PRD-292): a card answered as an approval
 * (`answered_by_approvers`: a held command, a session's plan, a brand kit proposal) only by an owner, admin or editor;
 * any other card by anyone `useCanAct` lets act. A member reads the former and gets no controls on it.
 */
export function useCanAnswer(q: { answered_by_approvers?: boolean }): boolean {
  const workspace = useWorkspaceOptional()
  const canAct = useCanAct()
  if (!canAct || q.answered_by_approvers !== true) return canAct
  const role = workspace?.workspace?.role
  return role == null ? workspace == null : APPROVAL_DECIDER_ROLES.includes(role)
}

/** Whether the person is a workspace viewer, as far as the workspace has said: false while it loads. */
export function useIsViewer(): boolean {
  const workspace = useWorkspaceOptional()
  return workspace?.isLoading !== true && workspace?.canEdit === false
}
