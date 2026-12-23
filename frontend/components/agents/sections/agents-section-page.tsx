'use client'

/**
 * PRD-291 §4.10 (US-204) — Org Chart and Skills, each a page of its own under Agent Management's head, in both
 * styles: Studio full bleed in its frame (`AgentsStudioFrame`), Classic in its own (`AgentsClassicFrame`), as the
 * Roster at `/agents` is drawn (app/agents/page.tsx). Neither page reads the agents, so the head carries no
 * Refresh, no New agent and no agent count: those are the Roster's.
 */
import type { ReactNode } from 'react'

import { AGENTS_AREA, AgentsClassicFrame } from '@/components/agents/agent-management'
import { AgentsStudioFrame } from '@/components/agents/studio/agent-management-studio'
import { MainLayout } from '@/components/layout/main-layout'
import { useAreaEntrance } from '@/hooks/use-area-entrance'
import { useIsStudio } from '@/hooks/use-studio-theme'
import type { AgentSection } from '@/lib/agents/tabs'

export interface AgentsSectionPageProps {
  /** The page: Org Chart or Skills (the Roster draws its own, with its controls). */
  readonly section: Exclude<AgentSection, 'roster'>
  /** The page's own body. */
  readonly children: ReactNode
}

export function AgentsSectionPage({ section, children }: AgentsSectionPageProps) {
  const isStudio = useIsStudio()
  // Org Chart and Skills are in Agent Management's area too, so a move from them to the Roster is not an arrival
  // and the Roster's entrance does not replay (hooks/use-area-entrance.ts).
  useAreaEntrance(AGENTS_AREA)
  if (isStudio) {
    return (
      <MainLayout fullBleed>
        <AgentsStudioFrame section={section}>{children}</AgentsStudioFrame>
      </MainLayout>
    )
  }
  return (
    <MainLayout>
      <AgentsClassicFrame section={section}>{children}</AgentsClassicFrame>
    </MainLayout>
  )
}
