'use client'

/** PRD-293 US-401 — the one manager rule (manager-rule.ts) for the person's role in the current workspace. */
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { isWorkspaceManager } from './manager-rule'

/** True for the workspace's owner or an admin; false for any other role, while it loads, and outside the provider. */
export function useIsWorkspaceManager(): boolean {
  return isWorkspaceManager(useWorkspaceOptional()?.workspace?.role)
}
