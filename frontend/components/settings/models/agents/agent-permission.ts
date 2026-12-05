/**
 * PRD-287 §4.7 — who may move an agent to another model: `agents:update`, which the workspace-role matrix
 * (`orchestrator/modules/policy/roles.py`) gives the owner, the admin and the editor, never the viewer. Auto's
 * fix also needs `workspace:manage` (the owner and the admin): the shared `isWorkspaceManager`.
 */
import type { Workspace } from '@/components/workspace-provider'

const CHANGE_AGENT_ROLES: ReadonlySet<Workspace['role']> = new Set<Workspace['role']>(['owner', 'admin', 'editor'])

export function canChangeAgents(role: Workspace['role'] | undefined): boolean {
  return !!role && CHANGE_AGENT_ROLES.has(role)
}
