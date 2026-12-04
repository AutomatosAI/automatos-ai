'use client'

/**
 * PRD-292 §4.10 — Governance's admin panes (Audit, Policy, Compliance) say who they are for instead of failing.
 *
 * Their routes answer a workspace owner or admin only (`require_workspace_admin`: /api/v1/governance/* and
 * /api/v1/gdpr/export, /erase-subject; core/auth/workspace_admin.py). GET /api/workspaces/current answers with the
 * caller's real workspace role ("owner" for the platform super-admin and the local operator), and
 * `mayManageKnowledge` reads that same gate from it (owner or admin; everyone in the local edition), so it is reused
 * here rather than a second rule written. Approvals is not wrapped: an editor answers it (PRD-266 D16) and a viewer's
 * refusal is said by the inbox itself (lib/grant-refusal.ts).
 *
 * While the workspace loads the pane waits; outside the workspace provider (an isolated mount) the pane is drawn and the
 * server decides.
 */
import type { ReactNode } from 'react'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { mayManageKnowledge } from '@/hooks/use-may-manage-knowledge'

/** The line a pane shows a person who is not a workspace admin. */
export function adminOnlyLine(what: string): string {
  return `${what} is for workspace admins. Ask an owner or admin of this workspace.`
}

export function AdminOnly({ what, children }: { readonly what: string; readonly children: ReactNode }) {
  const workspace = useWorkspaceOptional()
  if (!workspace) return <>{children}</>
  // First load only: a re-fetch of a known workspace keeps the pane (and its filters) mounted.
  if (workspace.isLoading && !workspace.workspace) return <p className="p-3 text-sm text-muted-foreground">Loading…</p>
  // The workspace could not be read: no role to judge by, so the pane is drawn and the server decides.
  if (!workspace.workspace) return <>{children}</>
  if (!mayManageKnowledge(workspace.workspace.role)) {
    return <p className="p-3 text-sm text-muted-foreground" data-testid="governance-admin-only">{adminOnlyLine(what)}</p>
  }
  return <>{children}</>
}
