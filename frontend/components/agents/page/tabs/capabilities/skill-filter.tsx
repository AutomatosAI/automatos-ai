'use client'

/** PRD-291 §4.9a (D31) — the Skills filter: a text box and an "On only" switch. View state only, never saved. */
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { ON_ONLY_LABEL, SKILL_FILTER_PLACEHOLDER } from './capabilities-copy'

const ON_ONLY_ID = 'agent-skills-on-only'

export interface SkillFilterProps {
  readonly text: string
  readonly onOnly: boolean
  onText(text: string): void
  onOnlyChange(onOnly: boolean): void
}

export function SkillFilter({ text, onOnly, onText, onOnlyChange }: SkillFilterProps) {
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-2" data-testid="skill-filter">
      <Input
        type="search" value={text} placeholder={SKILL_FILTER_PLACEHOLDER} aria-label={SKILL_FILTER_PLACEHOLDER}
        onChange={(event) => onText(event.target.value)} className="h-9 min-w-[12rem] max-w-sm flex-1"
      />
      <div className="flex items-center gap-2">
        <Switch id={ON_ONLY_ID} checked={onOnly} onCheckedChange={onOnlyChange} />
        <label htmlFor={ON_ONLY_ID} className="text-sm text-foreground">{ON_ONLY_LABEL}</label>
      </div>
    </div>
  )
}
