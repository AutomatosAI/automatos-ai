'use client'

import { useEffect } from 'react'
import { useRouter, useSearchParams } from 'next/navigation'

import { MainLayout } from '@/components/layout/main-layout'
import { AgentManagement } from '@/components/agents/agent-management'
import { AgentManagementStudio } from '@/components/agents/studio/agent-management-studio'
import { usePageAPI } from '@/hooks/use-page-api'
import { useIsStudio } from '@/hooks/use-studio-theme'
import { legacyAgentHref } from '@/lib/agents/agent-address'
import { legacySectionHref } from '@/lib/agents/tabs'

// Force dynamic rendering
export const dynamic = 'force-dynamic'

export default function AgentsPage() {
  // Set page name for API mock configuration
  usePageAPI('agents')
  const isStudio = useIsStudio()
  const router = useRouter()
  const params = useSearchParams()
  // PRD-291 §4.1: an old link to one agent (`?agent=`, `?agent_id=`) goes to the agent page, in place. §4.10: an
  // old `?tab=` link goes to that page's address (Org Chart, Skills; anything else the Roster at /agents). An agent
  // link wins, as its `tab` named one of the agent's tabs.
  const legacyHref = legacyAgentHref(params) ?? legacySectionHref(params)

  useEffect(() => {
    if (legacyHref) router.replace(legacyHref)
  }, [legacyHref, router])

  if (legacyHref) return null

  // PRD-244 W5a (two styles): the Studio style renders the Studio page on
  // desktop; the Classic style keeps AgentManagement. Below 1024 px both
  // styles use the Classic page until the mobile pass (PRD-245).
  if (isStudio) {
    return (
      <MainLayout fullBleed>
        <AgentManagementStudio />
      </MainLayout>
    )
  }

  return (
    <MainLayout>
      <AgentManagement />
    </MainLayout>
  )
}
