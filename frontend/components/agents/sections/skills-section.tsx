'use client'

/**
 * PRD-291 §4.10 (US-204) — the Skills page's body: the workspace's skills, in the Grid or List the Roster uses
 * (`useViewMode('agents')`, one choice for both pages, as when Skills was a tab).
 *
 * Classic drew Grid or List beside its tab row on every tab, Skills included, so the Skills page keeps it above
 * the skills. Studio drew it in the Roster's toolbar only, so its Skills page reads the choice and draws no toggle.
 */
import { WorkspaceSkillsTab } from '@/components/agents/skills/workspace-skills-tab'
import { ViewToggle } from '@/components/shared/view-toggle'
import { useViewMode } from '@/hooks/use-view-mode'
import { useIsStudio } from '@/hooks/use-studio-theme'

export function SkillsSection() {
  const isStudio = useIsStudio()
  const [viewMode, setViewMode] = useViewMode('agents')
  return (
    <>
      {!isStudio && (
        <div className="flex justify-end">
          <ViewToggle value={viewMode} onChange={setViewMode} />
        </div>
      )}
      <WorkspaceSkillsTab viewMode={viewMode} />
    </>
  )
}
