/** One skill of the workspace, as `GET /api/workspaces/{id}/skills` answers it, and the words its row and its card share. */
export interface WorkspaceSkill {
  readonly skill_id: number
  readonly name: string
  readonly description: string | null
  readonly category: string | null
  readonly skill_version: string | null
  readonly tags: string[] | null
  readonly estimated_tokens: number
  readonly skill_source: string | null
  readonly enabled_at: string | null
  readonly origin: 'marketplace' | 'workspace'
  readonly forked_from_skill_id: number | null
  readonly assigned_agent_count: number
}

/** What a person can do to a skill from its row or its card. */
export interface SkillActions {
  readonly onView: (skill: WorkspaceSkill) => void
  readonly onEdit: (skill: WorkspaceSkill) => void
  readonly onRemove: (skill: WorkspaceSkill) => void
}

/** Made or forked here, not the marketplace's own. */
export function isOwned(skill: WorkspaceSkill): boolean {
  return skill.origin === 'workspace'
}

/** A skill an agent uses is taken off the agent first. */
export function canRemove(skill: WorkspaceSkill): boolean {
  return skill.assigned_agent_count === 0
}

export function sourceLabel(skill: WorkspaceSkill): string {
  if (!isOwned(skill)) return 'Marketplace'
  return skill.forked_from_skill_id ? 'Forked' : 'Yours'
}

/** Saving a marketplace skill makes the workspace a copy of its own. */
export function editLabel(skill: WorkspaceSkill): string {
  return isOwned(skill) ? 'Edit' : 'Fork & edit'
}

export function removeLabel(skill: WorkspaceSkill): string {
  return isOwned(skill) ? 'Delete from workspace' : 'Remove from workspace'
}

/** A category that was cleared is stored as ''. */
export function categoryLabel(skill: WorkspaceSkill): string {
  return skill.category || 'Uncategorised'
}

export function tokensLabel(skill: WorkspaceSkill): string {
  return `~${skill.estimated_tokens.toLocaleString()} tok`
}

export function agentsLabel(count: number): string {
  return `${count} ${count === 1 ? 'agent' : 'agents'}`
}
