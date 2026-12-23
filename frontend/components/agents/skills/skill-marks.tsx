/** The marks a skill's row and its card share: its icon, where it came from and its version. */
import { Brain, GitBranch, ShoppingBag } from 'lucide-react'

import { PremiumIcon } from '@/components/shared'
import { Badge } from '@/components/ui/badge'

import { isOwned, sourceLabel, type WorkspaceSkill } from './workspace-skill'

/** The icon the platform keeps for the skill's category, or the plain one. */
export function SkillIcon({ iconName, size }: { readonly iconName: string | null; readonly size: number }) {
  if (iconName) return <PremiumIcon name={iconName} size={size} className="text-primary" />
  return <Brain className="h-5 w-5" aria-hidden="true" />
}

export function SourceBadge({ skill }: { readonly skill: WorkspaceSkill }) {
  const Icon = isOwned(skill) ? GitBranch : ShoppingBag
  return (
    <Badge variant={isOwned(skill) ? 'secondary' : 'outline'} className="shrink-0 text-[10px]">
      <Icon className="mr-1 h-3 w-3" aria-hidden="true" />
      {sourceLabel(skill)}
    </Badge>
  )
}

export function VersionBadge({ skill }: { readonly skill: WorkspaceSkill }) {
  if (!skill.skill_version) return null
  return <Badge variant="outline" className="shrink-0 text-[10px]">v{skill.skill_version}</Badge>
}
