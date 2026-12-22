'use client'

import { OrgChartTab } from '@/components/agents/org-chart-tab'
import { AgentsSectionPage } from '@/components/agents/sections/agents-section-page'
import { usePageAPI } from '@/hooks/use-page-api'

// Force dynamic rendering, as /agents does
export const dynamic = 'force-dynamic'

/** PRD-291 §4.10 (US-204) — `/agents/org-chart`: Org Chart under Agent Management's head, in both styles. */
export default function OrgChartRoute() {
  usePageAPI('agents')
  return (
    <AgentsSectionPage section="org-chart">
      <OrgChartTab />
    </AgentsSectionPage>
  )
}
