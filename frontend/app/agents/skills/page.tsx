'use client'

import { AgentsSectionPage } from '@/components/agents/sections/agents-section-page'
import { WorkspaceSkillsTab } from '@/components/agents/skills/workspace-skills-tab'
import { usePageAPI } from '@/hooks/use-page-api'

// Force dynamic rendering, as /agents does
export const dynamic = 'force-dynamic'

/** PRD-291 §4.10 (US-204) — `/agents/skills`: the workspace's skills under Agent Management's head, in both styles. */
export default function SkillsRoute() {
  usePageAPI('agents')
  return (
    <AgentsSectionPage section="skills">
      <WorkspaceSkillsTab />
    </AgentsSectionPage>
  )
}
