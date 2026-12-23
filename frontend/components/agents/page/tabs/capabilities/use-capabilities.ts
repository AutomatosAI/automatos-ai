'use client'

/**
 * PRD-291 §4.3, PRD-315 7.5 — the Capabilities tab's two lists, their reads, and their two parts of the page's one
 * Save. A press only changes the page; Save sends every change, through the routes the switches always used:
 *
 * - Plugins: `GET /api/workspaces/{ws}/plugins` and `GET /api/agents/{id}/plugins`; Save
 *   sends `PUT /api/agents/{id}/plugins` with the full id list (its order is the plugins' order of use).
 * - Skills: `GET /api/workspaces/{ws}/skills` and `GET /api/agents/{id}/skills`; Save sends one
 *   `POST /api/agents/{id}/skills` with the ids switched on, and a `DELETE /api/agents/{id}/skills/{id}` for each
 *   one switched off.
 *
 * Saving the plugins also attaches their skills to the agent on the server. So the plugins save first, and the
 * skills are read again before that save is done: the skills' own save then works from what the server has, and a
 * skill switched off here stays off. Two parts, so a failure names the list that was not saved.
 */
import { useWorkspace } from '@/components/workspace-provider'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { apiClient } from '@/lib/api-client'
import { PLUGINS_SAVED_AS, SKILLS_SAVED_AS } from './capabilities-copy'
import {
  assignedPluginIdsOf, assignedSkillIdsOf, changesOf, withChanges, workspacePluginsOf, workspaceSkillsOf,
} from './capabilities-model'
import type { SwitchChanges, WorkspacePlugin, WorkspaceSkill } from './capabilities-model'
import { useSwitchList } from './use-switch-list'
import type { SwitchList } from './use-switch-list'

/** The tab whose dot says a switch is unsaved. */
const AREA = 'capabilities'
export const PLUGINS_PART_ID = 'capabilities-plugins'
export const SKILLS_PART_ID = 'capabilities-skills'

type Plugins = SwitchList<WorkspacePlugin, string>
type Skills = SwitchList<WorkspaceSkill, number>

export interface Capabilities {
  readonly plugins: Plugins
  readonly skills: Skills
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

async function savePlugins(agentId: number, plugins: Plugins): Promise<void> {
  const list = plugins.latest()
  if (list.state !== 'ready') return
  const sent = withChanges(list.saved, changesOf(list.saved, list.on))
  await apiClient.put(`/api/agents/${agentId}/plugins`, { plugin_ids: Array.from(sent) })
  plugins.setSaved(sent)
}

/** One call of the skills' save, and what the server has changed once it worked. */
interface SkillCall {
  readonly change: SwitchChanges<number>
  send(): Promise<unknown>
}

function skillCalls(agentId: number, { added, removed }: SwitchChanges<number>): readonly SkillCall[] {
  const path = `/api/agents/${agentId}/skills`
  const add: readonly SkillCall[] = added.length === 0 ? [] : [{ change: { added, removed: [] }, send: () => apiClient.post(path, added) }]
  const remove = removed.map((id): SkillCall => ({ change: { added: [], removed: [id] }, send: () => apiClient.delete(`${path}/${id}`) }))
  return [...add, ...remove]
}

/** Sends every change past a failure, so one skill does not hold the others back; the first failure is the part's. */
async function saveSkills(agentId: number, skills: Skills): Promise<void> {
  const list = skills.latest()
  if (list.state !== 'ready') return
  const failures: unknown[] = []
  let saved = list.saved
  for (const call of skillCalls(agentId, changesOf(list.saved, list.on))) {
    try {
      await call.send()
      saved = withChanges(saved, call.change)
      skills.setSaved(saved)
    } catch (error: unknown) {
      console.error('A skill change did not save:', error)
      failures.push(error)
    }
  }
  if (failures.length > 0) throw failures[0]
}

export function useCapabilities(agentId: number, refetch: () => void): Capabilities {
  const workspaceId = useWorkspace().workspace?.id ?? null
  const readKey = workspaceId ? `${workspaceId}:${agentId}` : null
  const plugins = useSwitchList<WorkspacePlugin, string>({ readKey, read: () => readPlugins(workspaceId as string, agentId) })
  const skills = useSwitchList<WorkspaceSkill, number>({ readKey, read: () => readSkills(workspaceId as string, agentId) })

  // Registered in this order, which is the order Save runs them in: see the note above.
  useDraftPart({
    id: PLUGINS_PART_ID, area: AREA, label: PLUGINS_SAVED_AS, dirty: plugins.dirty,
    save: async () => {
      await savePlugins(agentId, plugins)
      await skills.reload()
      refetch()
    },
    discard: plugins.discard,
  })
  useDraftPart({
    id: SKILLS_PART_ID, area: AREA, label: SKILLS_SAVED_AS, dirty: skills.dirty,
    save: async () => {
      try {
        await saveSkills(agentId, skills)
      } finally {
        refetch()
      }
    },
    discard: skills.discard,
  })
  return { plugins, skills }
}
