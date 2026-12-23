'use client'

/** The workspace's skills: read when the page opens and again after each change, and taken out of the workspace. */
import { useCallback, useEffect, useState } from 'react'
import { toast } from 'sonner'

import { useWorkspace } from '@/components/workspace-provider'
import { useSkillsApi } from '@/hooks/use-skills-api'

import { isOwned, type WorkspaceSkill } from './workspace-skill'

export interface WorkspaceSkills {
  readonly skills: readonly WorkspaceSkill[]
  /** How many skills the marketplace's catalogue holds. */
  readonly marketplaceTotal: number
  readonly loading: boolean
  /** The last read failed: the list may be missing skills. */
  readonly failed: boolean
  readonly reload: () => Promise<void>
  /** Deletes a skill of the workspace's own, or takes a marketplace one out. False: it did not happen (a toast says why). */
  readonly remove: (skill: WorkspaceSkill) => Promise<boolean>
}

export function useWorkspaceSkills(): WorkspaceSkills {
  const { workspace } = useWorkspace()
  const { listWorkspaceSkills, deleteWorkspaceSkill, disableWorkspaceSkill } = useSkillsApi()
  const workspaceId = workspace?.id
  const [skills, setSkills] = useState<readonly WorkspaceSkill[]>([])
  const [marketplaceTotal, setMarketplaceTotal] = useState(0)
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)

  const reload = useCallback(async () => {
    if (!workspaceId) return
    setLoading(true)
    try {
      const result = await listWorkspaceSkills(workspaceId)
      setSkills(result.items)
      setMarketplaceTotal(result.marketplace_total ?? 0)
      setFailed(false)
    } catch (error) {
      setFailed(true)
      toast.error('Failed to load skills', { description: error instanceof Error ? error.message : undefined })
    } finally {
      setLoading(false)
    }
  }, [workspaceId, listWorkspaceSkills])

  useEffect(() => {
    void reload()
  }, [reload])

  const remove = useCallback(async (skill: WorkspaceSkill) => {
    if (!workspaceId) return false
    // The workspace's own skill is deleted; a marketplace one stays in the catalogue.
    const removed = isOwned(skill)
      ? await deleteWorkspaceSkill(workspaceId, skill.skill_id)
      : await disableWorkspaceSkill(workspaceId, skill.skill_id)
    if (removed) void reload()
    return removed
  }, [workspaceId, deleteWorkspaceSkill, disableWorkspaceSkill, reload])

  return { skills, marketplaceTotal, loading, failed, reload, remove }
}
