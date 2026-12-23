'use client'

/** The Skills page's search and filters. They look through every skill the workspace has, not the rows drawn. */
import { useMemo, useState, type ReactNode } from 'react'
import { GitBranch, ShoppingBag } from 'lucide-react'

import { Button } from '@/components/ui/button'

import { isOwned, type WorkspaceSkill } from './workspace-skill'

type Source = 'all' | WorkspaceSkill['origin']
type Assignment = 'all' | 'assigned' | 'unassigned'

export interface SkillFilters {
  readonly search: string
  readonly setSearch: (text: string) => void
  readonly source: Source
  readonly setSource: (source: Source) => void
  readonly assignment: Assignment
  readonly setAssignment: (assignment: Assignment) => void
  /** Every skill that matches. */
  readonly matching: readonly WorkspaceSkill[]
  /** Something is typed or chosen, so an empty list means "no match", not "no skills". */
  readonly narrowed: boolean
}

function matchesText(skill: WorkspaceSkill, text: string): boolean {
  if (!text) return true
  return [skill.name, skill.description ?? '', ...(skill.tags ?? [])].some((words) => words.toLowerCase().includes(text))
}

function matchesAssignment(skill: WorkspaceSkill, assignment: Assignment): boolean {
  return assignment === 'all' || (skill.assigned_agent_count > 0) === (assignment === 'assigned')
}

export function useSkillFilters(skills: readonly WorkspaceSkill[]): SkillFilters {
  const [search, setSearch] = useState('')
  const [source, setSource] = useState<Source>('all')
  const [assignment, setAssignment] = useState<Assignment>('all')
  const matching = useMemo(() => {
    const text = search.trim().toLowerCase()
    return skills.filter((skill) =>
      (source === 'all' || skill.origin === source) && matchesAssignment(skill, assignment) && matchesText(skill, text))
  }, [skills, search, source, assignment])
  const narrowed = search.trim() !== '' || source !== 'all' || assignment !== 'all'
  return { search, setSearch, source, setSource, assignment, setAssignment, matching, narrowed }
}

/** A filter's count: in the chosen button's own text colour, so it reads on the fill (PRD-315 2.9). */
function FilterCount({ chosen, count }: { readonly chosen: boolean; readonly count: number }) {
  return (
    <span className={`ml-1.5 text-xs ${chosen ? 'text-primary-foreground' : 'text-muted-foreground'}`}>{count}</span>
  )
}

interface FilterButtonProps {
  readonly chosen: boolean
  readonly onChoose: () => void
  readonly count?: number
  readonly title?: string
  readonly children: ReactNode
}

function FilterButton({ chosen, onChoose, count, title, children }: FilterButtonProps) {
  return (
    <Button variant={chosen ? 'default' : 'outline'} size="sm" onClick={onChoose} title={title}>
      {children}
      {count !== undefined && <>{' '}<FilterCount chosen={chosen} count={count} /></>}
    </Button>
  )
}

export interface SkillsFiltersProps {
  readonly skills: readonly WorkspaceSkill[]
  readonly marketplaceTotal: number
  readonly filters: SkillFilters
}

/** Where a skill came from, and whether an agent uses it, each choice with how many skills it holds. */
export function SkillsFilters({ skills, marketplaceTotal, filters }: SkillsFiltersProps) {
  const { source, setSource, assignment, setAssignment } = filters
  const owned = skills.filter(isOwned).length
  const installed = skills.length - owned
  const assigned = skills.filter((skill) => skill.assigned_agent_count > 0).length
  const catalogue = marketplaceTotal > 0 ? ` (the marketplace catalogue has ${marketplaceTotal} total)` : ''
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="text-xs uppercase tracking-wide text-muted-foreground mr-1">Source</span>
      <FilterButton chosen={source === 'all'} onChoose={() => setSource('all')} count={skills.length}>All</FilterButton>
      <FilterButton
        chosen={source === 'workspace'} onChoose={() => setSource('workspace')} count={owned}
        title="Skills you created or forked into this workspace"
      >
        <GitBranch className="mr-1.5 h-3.5 w-3.5" />
        Created here
      </FilterButton>
      <FilterButton
        chosen={source === 'marketplace'} onChoose={() => setSource('marketplace')} count={installed}
        title={`${installed} added to this workspace${catalogue}`}
      >
        <ShoppingBag className="mr-1.5 h-3.5 w-3.5" />
        Added
      </FilterButton>

      <span className="ml-3 text-xs uppercase tracking-wide text-muted-foreground mr-1">Agent assignment</span>
      <FilterButton
        chosen={assignment === 'all'} onChoose={() => setAssignment('all')}
        title="Show every skill regardless of agent assignment"
      >
        All
      </FilterButton>
      <FilterButton
        chosen={assignment === 'assigned'} onChoose={() => setAssignment('assigned')} count={assigned}
        title="Skills assigned to one or more agents in this workspace"
      >
        Assigned to agent
      </FilterButton>
      <FilterButton
        chosen={assignment === 'unassigned'} onChoose={() => setAssignment('unassigned')} count={skills.length - assigned}
        title="Skills installed in your workspace but not assigned to any agent"
      >
        Not assigned
      </FilterButton>
    </div>
  )
}
