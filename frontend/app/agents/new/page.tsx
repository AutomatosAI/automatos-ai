'use client'

import { NewAgentPage } from '@/components/agents/page/agent-page'
import { MainLayout } from '@/components/layout/main-layout'
import { usePageAPI } from '@/hooks/use-page-api'

// Force dynamic rendering, as /agents does
export const dynamic = 'force-dynamic'

/** PRD-291 §4.1, §4.6 — `/agents/new`: the agent list on the left, the New agent form in place of the tabs. */
export default function NewAgentRoute() {
  usePageAPI('agents')
  return (
    <MainLayout fullBleed>
      <NewAgentPage />
    </MainLayout>
  )
}
