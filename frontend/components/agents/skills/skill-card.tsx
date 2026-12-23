'use client'

/** One skill as a card, with a button for each thing its row's menu does. */
import { Eye, Pencil, Trash2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'

import { SkillIcon, SourceBadge, VersionBadge } from './skill-marks'
import type { SkillItemProps } from './skill-row'
import { agentsLabel, canRemove, categoryLabel, editLabel, removeLabel, tokensLabel } from './workspace-skill'

function CardActions({ skill, onView, onEdit, onRemove }: Omit<SkillItemProps, 'iconName'>) {
  return (
    <div className="flex gap-2 pt-1">
      <Button variant="outline" size="sm" className="flex-1" onClick={() => onView(skill)}>
        <Eye className="mr-1.5 h-3.5 w-3.5" />
        View
      </Button>
      <Button variant="outline" size="sm" className="flex-1" onClick={() => onEdit(skill)}>
        <Pencil className="mr-1.5 h-3.5 w-3.5" />
        {editLabel(skill)}
      </Button>
      {canRemove(skill) && (
        <Button
          variant="outline"
          size="icon"
          className="h-9 w-9 shrink-0 text-destructive hover:text-destructive hover:border-destructive/50"
          onClick={() => onRemove(skill)}
          aria-label={removeLabel(skill)}
          title={removeLabel(skill)}
        >
          <Trash2 className="h-3.5 w-3.5" />
        </Button>
      )}
    </div>
  )
}

export function SkillCard({ skill, iconName, ...actions }: SkillItemProps) {
  const used = skill.assigned_agent_count > 0
  return (
    <Card data-testid="skill-card" className="glass-card group transition-all hover:border-primary/40">
      <CardContent className="p-5 space-y-3">
        <div className="flex items-start justify-between gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
            <SkillIcon iconName={iconName} size={28} />
          </div>
          <div className="flex flex-wrap justify-end gap-1.5">
            <SourceBadge skill={skill} />
            <VersionBadge skill={skill} />
          </div>
        </div>

        <div>
          <h3 className="font-semibold text-base line-clamp-1">{skill.name}</h3>
          {skill.description && (
            <p className="mt-1 text-sm text-muted-foreground line-clamp-2">{skill.description}</p>
          )}
        </div>

        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{categoryLabel(skill)}</span>
          <span className="tabular-nums">{tokensLabel(skill)}</span>
        </div>

        <p className={used ? 'text-xs text-foreground' : 'text-xs text-muted-foreground'}>
          {used ? `Assigned to ${agentsLabel(skill.assigned_agent_count)}` : 'Unassigned'}
        </p>

        <CardActions skill={skill} {...actions} />
      </CardContent>
    </Card>
  )
}
