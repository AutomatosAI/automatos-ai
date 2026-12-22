'use client'

/**
 * PRD-315 6.1 — one skill as a row: its name, one line on it, where it came from and how many agents use it. The
 * name opens it; editing and removing are in the row's menu. On a phone what is known of it goes under the line.
 */
import { Eye, MoreVertical, Pencil, Trash2 } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'

import { SkillIcon, SourceBadge, VersionBadge } from './skill-marks'
import {
  agentsLabel, canRemove, categoryLabel, editLabel, removeLabel, tokensLabel, type SkillActions, type WorkspaceSkill,
} from './workspace-skill'

export interface SkillItemProps extends SkillActions {
  readonly skill: WorkspaceSkill
  readonly iconName: string | null
}

const ITEM = cn('gap-2', TOUCH_TARGET)
const ICON = 'h-4 w-4'

/** Not modal, so the dialog an item opens takes the keyboard cleanly. */
function SkillMenu({ skill, onView, onEdit, onRemove }: SkillActions & { readonly skill: WorkspaceSkill }) {
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <Button aria-label={`Actions for ${skill.name}`} variant="ghost" size="icon" className={cn('h-8 w-8 shrink-0 [@media(pointer:coarse)]:w-11', TOUCH_TARGET)}>
          <MoreVertical className={ICON} aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem className={ITEM} onSelect={() => onView(skill)}>
          <Eye className={ICON} aria-hidden="true" />
          View
        </DropdownMenuItem>
        <DropdownMenuItem className={ITEM} onSelect={() => onEdit(skill)}>
          <Pencil className={ICON} aria-hidden="true" />
          {editLabel(skill)}
        </DropdownMenuItem>
        {canRemove(skill) && (
          <DropdownMenuItem className={cn(ITEM, 'text-destructive')} onSelect={() => onRemove(skill)}>
            <Trash2 className={ICON} aria-hidden="true" />
            {removeLabel(skill)}
          </DropdownMenuItem>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** The columns beside the name; one wrapped line under it on a phone. */
function SkillFacts({ skill }: { readonly skill: WorkspaceSkill }) {
  const used = skill.assigned_agent_count > 0
  return (
    <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground sm:flex-nowrap">
      <span className="flex sm:w-[104px]"><SourceBadge skill={skill} /></span>
      <span className={cn('sm:w-20', used && 'text-foreground')}>{used ? agentsLabel(skill.assigned_agent_count) : 'Unassigned'}</span>
      <span className="hidden w-28 truncate lg:block">{categoryLabel(skill)}</span>
      <span className="hidden w-20 text-right tabular-nums lg:block">{tokensLabel(skill)}</span>
    </div>
  )
}

export function SkillRow({ skill, iconName, ...actions }: SkillItemProps) {
  return (
    <li data-testid="skill-row" className="glass-card flex items-center gap-3 p-3 transition-colors hover:border-primary/40">
      <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-primary/10 text-primary">
        <SkillIcon iconName={iconName} size={22} />
      </div>
      <div className="flex min-w-0 flex-1 flex-col gap-1 sm:flex-row sm:items-center sm:gap-4">
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <button
              type="button"
              title={skill.name}
              onClick={() => actions.onView(skill)}
              className={cn('block min-w-0 truncate rounded-sm text-left font-medium hover:underline', FOCUS_RING, TOUCH_TARGET)}
            >
              {skill.name}
            </button>
            <VersionBadge skill={skill} />
          </div>
          {skill.description && <p className="truncate text-xs text-muted-foreground" title={skill.description}>{skill.description}</p>}
        </div>
        <SkillFacts skill={skill} />
      </div>
      <SkillMenu skill={skill} {...actions} />
    </li>
  )
}
