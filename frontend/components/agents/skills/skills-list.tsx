'use client'

/** PRD-315 6.1 — the skills that match, as rows or as cards: the first of them, then "Show more". */
import { ShowMore, type FirstRows } from '@/components/shared/fold/show-more'
import type { ViewMode } from '@/components/shared/view-toggle'
import { Card, CardContent } from '@/components/ui/card'

import { SkillCard } from './skill-card'
import { SkillRow } from './skill-row'
import type { SkillActions, WorkspaceSkill } from './workspace-skill'

const ROWS_CLASS = 'm-0 list-none space-y-2 p-0'
const CARDS_CLASS = 'grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4'
const LOADING_ROWS = [0, 1, 2, 3, 4]
const LOADING_CARDS = [0, 1, 2, 3, 4, 5, 6, 7]

export interface SkillsListProps extends SkillActions {
  readonly list: FirstRows<WorkspaceSkill>
  readonly viewMode: ViewMode
  readonly iconFor: (skill: WorkspaceSkill) => string | null
}

export function SkillsList({ list, viewMode, iconFor, ...actions }: SkillsListProps) {
  const Item = viewMode === 'list' ? SkillRow : SkillCard
  const items = list.shown.map((skill) => (
    <Item key={skill.skill_id} skill={skill} iconName={iconFor(skill)} {...actions} />
  ))
  return (
    <div>
      {viewMode === 'list'
        ? <ul aria-label="Skills" className={ROWS_CLASS}>{items}</ul>
        : <div className={CARDS_CLASS}>{items}</div>}
      <ShowMore list={list} testId="skills-more" />
    </div>
  )
}

export function SkillsLoading({ viewMode }: { readonly viewMode: ViewMode }) {
  if (viewMode === 'list') {
    return (
      <div className="space-y-2">
        {LOADING_ROWS.map((row) => (
          <div key={row} className="glass-card flex items-center gap-4 p-3">
            <div className="h-9 w-9 rounded-md bg-secondary/50" />
            <div className="flex-1 space-y-2">
              <div className="h-3 w-1/3 rounded bg-secondary/50" />
              <div className="h-2 w-2/3 rounded bg-secondary/30" />
            </div>
          </div>
        ))}
      </div>
    )
  }
  return (
    <div className={CARDS_CLASS}>
      {LOADING_CARDS.map((card) => (
        <Card key={card} className="glass-card">
          <CardContent className="p-5 space-y-3">
            <div className="h-10 w-10 rounded-lg bg-secondary/50" />
            <div className="h-4 w-2/3 rounded bg-secondary/50" />
            <div className="h-3 w-full rounded bg-secondary/30" />
            <div className="h-3 w-4/5 rounded bg-secondary/30" />
          </CardContent>
        </Card>
      ))}
    </div>
  )
}
