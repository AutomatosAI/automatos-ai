'use client'

/**
 * PRD-291 §4.3 — the Capabilities tab's two lists, with the Configure popup's reads and saves:
 *
 * - Capabilities: `GET /api/workspaces/{ws}/plugins` and `GET /api/agents/{id}/plugins`; a switch sends
 *   `PUT /api/agents/{id}/plugins` with the full id list.
 * - Skills: `GET /api/workspaces/{ws}/skills` and `GET /api/agents/{id}/skills`; a switch sends
 *   `POST /api/agents/{id}/skills` with `[id]`, or `DELETE /api/agents/{id}/skills/{id}`.
 *
 * Saving a plugin also attaches that plugin's skills to the agent on the server, so the skills list is read
 * again after a plugin switch saves (the popup left it stale).
 */
import { useWorkspace } from '@/components/workspace-provider'
import { apiClient } from '@/lib/api-client'
import {
  assignedPluginIdsOf, assignedSkillIdsOf, workspacePluginsOf, workspaceSkillsOf,
} from './capabilities-model'
import type { WorkspacePlugin, WorkspaceSkill } from './capabilities-model'
import { useSwitchList } from './use-switch-list'
import type { SwitchList } from './use-switch-list'

export interface Capabilities {
  readonly plugins: SwitchList<WorkspacePlugin, string>
  readonly skills: SwitchList<WorkspaceSkill, number>
}

async function readPlugins(workspaceId: string, agentId: number) {
  const [workspace, agent] = await Promise.all([
    apiClient.get<unknown>(`/api/workspaces/${workspaceId}/plugins`),
    apiClient.get<unknown>(`/api/agents/${agentId}/plugins`),
  ])
  return { rows: workspacePluginsOf(workspace), on: assignedPluginIdsOf(agent) }
}

async function readSkills(workspaceId: string, agentId: number) {
  const [workspace, agent] = await Promise.all([
    apiClient.get<unknown>(`/api/workspaces/${workspaceId}/skills`),
    apiClient.get<unknown>(`/api/agents/${agentId}/skills`),
  ])
  return { rows: workspaceSkillsOf(workspace), on: assignedSkillIdsOf(agent) }
}

async function saveSkill(agentId: number, skillId: number, wasOn: boolean): Promise<void> {
  if (wasOn) {
    await apiClient.delete(`/api/agents/${agentId}/skills/${skillId}`)
    return
  }
  await apiClient.post(`/api/agents/${agentId}/skills`, [skillId])
}

export function useCapabilities(agentId: number, refetch: () => void): Capabilities {
  const workspaceId = useWorkspace().workspace?.id ?? null
  const readKey = workspaceId ? `${workspaceId}:${agentId}` : null

  const skills = useSwitchList<WorkspaceSkill, number>({
    readKey,
    read: () => readSkills(workspaceId as string, agentId),
    persist: (_next, id, wasOn) => saveSkill(agentId, id, wasOn),
    onSaved: refetch,
  })
  const plugins = useSwitchList<WorkspacePlugin, string>({
    readKey,
    read: () => readPlugins(workspaceId as string, agentId),
    persist: async (next) => {
      await apiClient.put(`/api/agents/${agentId}/plugins`, { plugin_ids: Array.from(next) })
    },
    onSaved: () => {
      skills.reload()
      refetch()
    },
  })
  return { plugins, skills }
}
