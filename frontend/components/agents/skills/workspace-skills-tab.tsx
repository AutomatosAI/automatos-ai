'use client'

/**
 * The workspace's skills: those installed from the marketplace and those made or forked here. A skill's name opens
 * it; editing a marketplace skill makes the workspace a copy on its first save; "New Skill" takes a pasted or
 * uploaded file.
 *
 * PRD-315 6.1: they are rows, with a switch to cards that this browser remembers, and the first of them are drawn
 * until more are asked for. The search and the filters look through all of them.
 */
import { useCallback, useState } from 'react'
import { Brain, Plus, Search } from 'lucide-react'

import { EmptyState } from '@/components/shared/empty-state'
import { ErrorState } from '@/components/shared/error-state'
import { useFirstRows } from '@/components/shared/fold/show-more'
import { ViewToggle, type ViewMode } from '@/components/shared/view-toggle'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useSystemIcons } from '@/hooks/use-system-config-api'
import { useViewMode } from '@/hooks/use-view-mode'

import { RemoveSkillDialog } from './remove-skill-dialog'
import { SkillEditorModal, type SkillEditorMode } from './skill-editor-modal'
import { SkillsFilters, useSkillFilters } from './skills-filters'
import { SkillsList, SkillsLoading } from './skills-list'
import { useWorkspaceSkills } from './use-workspace-skills'
import type { SkillActions, WorkspaceSkill } from './workspace-skill'

/** Rows or cards is this page's own choice, apart from the Roster's and the skill picker's. */
const VIEW_KEY = 'workspace-skills'
/** The switch's buttons are 44 px on a touch screen. */
const TOUCH_TOGGLE = '[@media(pointer:coarse)]:[&_button]:h-11 [@media(pointer:coarse)]:[&_button]:w-11'
/** The icon of a skill whose category has none. */
const FALLBACK_ICON = 'global_skill'

function SkillsHead({ count }: { readonly count: number }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-2">
      <div>
        <h2 className="text-lg font-semibold leading-tight">Skills in your workspace</h2>
        <p className="text-xs text-muted-foreground">
          Everything added or created here. Use the filters below to triage what&apos;s actually wired to an agent.
        </p>
      </div>
      <div className="text-xs text-muted-foreground tabular-nums">
        {count} {count === 1 ? 'skill' : 'skills'}
      </div>
    </div>
  )
}

interface SkillsToolbarProps {
  readonly search: string
  readonly onSearch: (text: string) => void
  readonly viewMode: ViewMode
  readonly onViewMode: (mode: ViewMode) => void
  readonly onNew: () => void
}

function SkillsToolbar({ search, onSearch, viewMode, onViewMode, onNew }: SkillsToolbarProps) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
      <div className="relative flex-1 min-w-[220px] max-w-md">
        <Search className="pointer-events-none z-10 absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-foreground" />
        <Input value={search} onChange={(event) => onSearch(event.target.value)} placeholder="Search skills…" className="pl-9" />
      </div>
      <div className="ml-auto flex items-center gap-3">
        <ViewToggle value={viewMode} onChange={onViewMode} className={TOUCH_TOGGLE} />
        <Button onClick={onNew}>
          <Plus className="mr-2 h-4 w-4" />
          New Skill
        </Button>
      </div>
    </div>
  )
}

function NoSkills({ narrowed, onNew }: { readonly narrowed: boolean; readonly onNew: () => void }) {
  if (narrowed) {
    return (
      <div className="flex flex-col items-center justify-center gap-3 py-16 text-center text-muted-foreground">
        <Search className="h-10 w-10" strokeWidth={1.5} />
        <div className="text-sm">No skills match your filters.</div>
      </div>
    )
  }
  return (
    <EmptyState
      icon={Brain}
      title="No skills yet"
      description="Skills give your agents repeatable how-tos. Add one from the Marketplace, or paste a SKILL.md to author your own."
      action={<Button onClick={onNew}><Plus className="mr-2 h-4 w-4" />New Skill</Button>}
    />
  )
}

interface OpenEditor {
  readonly open: boolean
  readonly mode: SkillEditorMode
  readonly skillId: number | null
}

const EDITOR_CLOSED: OpenEditor = { open: false, mode: 'view', skillId: null }

/** The icon the platform keeps for each skill's category. */
function useSkillIcons(): (skill: WorkspaceSkill) => string | null {
  const { data: icons = {} } = useSystemIcons()
  return (skill) => (skill.category && icons[skill.category]) || icons[FALLBACK_ICON] || null
}

export function WorkspaceSkillsTab() {
  const { skills, marketplaceTotal, loading, failed, reload, remove } = useWorkspaceSkills()
  const filters = useSkillFilters(skills)
  const list = useFirstRows(filters.matching)
  const iconFor = useSkillIcons()
  const [viewMode, setViewMode] = useViewMode(VIEW_KEY, 'list')
  const [editor, setEditor] = useState<OpenEditor>(EDITOR_CLOSED)
  const [removing, setRemoving] = useState<WorkspaceSkill | null>(null)

  const openNew = () => setEditor({ open: true, mode: 'new', skillId: null })
  const actions: SkillActions = {
    onView: (skill) => setEditor({ open: true, mode: 'view', skillId: skill.skill_id }),
    onEdit: (skill) => setEditor({ open: true, mode: 'edit', skillId: skill.skill_id }),
    onRemove: setRemoving,
  }
  const closeEditor = useCallback((didChange: boolean) => {
    setEditor((now) => ({ ...now, open: false }))
    if (didChange) void reload()
  }, [reload])

  const body = () => {
    if (loading) return <SkillsLoading viewMode={viewMode} />
    if (failed && skills.length === 0) {
      return <ErrorState title="The skills did not load" description="Nothing was changed. Check your connection, then try again." onRetry={() => void reload()} />
    }
    if (list.total === 0) return <NoSkills narrowed={filters.narrowed} onNew={openNew} />
    return <SkillsList list={list} viewMode={viewMode} iconFor={iconFor} {...actions} />
  }

  return (
    <div className="space-y-4">
      <SkillsHead count={skills.length} />
      <SkillsToolbar search={filters.search} onSearch={filters.setSearch} viewMode={viewMode} onViewMode={setViewMode} onNew={openNew} />
      <SkillsFilters skills={skills} marketplaceTotal={marketplaceTotal} filters={filters} />
      {body()}
      <SkillEditorModal open={editor.open} mode={editor.mode} skillId={editor.skillId} onClose={closeEditor} onAssigned={() => void reload()} />
      <RemoveSkillDialog skill={removing} onClose={() => setRemoving(null)} onRemove={remove} />
    </div>
  )
}
