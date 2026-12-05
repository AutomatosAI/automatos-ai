/**
 * PRD-293 US-401 (§4.5, §4.10) — the one rule for "may manage this workspace": the workspace owner or an admin,
 * the roles that hold `workspace:manage` on the server (`modules/policy/roles.py`'s `ROLE_PERMISSIONS`). Every
 * screen that draws a manager's control (Auto's proactive switch and caps, Auto Live, themes, models, modules,
 * cloud sync, API keys) asks this; the server's own checks stay as they are. The hook over the workspace is
 * `useIsWorkspaceManager` (use-workspace-manager.ts).
 */
import type { Workspace } from '@/components/workspace-provider'

export type WorkspaceRole = Workspace['role']

const MANAGER_ROLES: ReadonlySet<WorkspaceRole> = new Set<WorkspaceRole>(['owner', 'admin'])

/** True for the workspace owner and an admin; false for every other role, and while no role is known. */
export function isWorkspaceManager(role: WorkspaceRole | null | undefined): boolean {
  return !!role && MANAGER_ROLES.has(role)
}
