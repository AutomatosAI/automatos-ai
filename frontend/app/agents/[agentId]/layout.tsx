'use client'

import type { ReactNode } from 'react'
import { useParams } from 'next/navigation'

import { AgentPage } from '@/components/agents/page/agent-page'
import { MainLayout } from '@/components/layout/main-layout'
import { usePageAPI } from '@/hooks/use-page-api'
import { parseAgentTab } from '@/lib/agents/agent-address'

/**
 * PRD-291 §4.1 — `/agents/<id>` and `/agents/<id>/<tab>`. The agent page is drawn here, in the layout of
 * the agent's segment, not in the tab's page: Next keeps a layout mounted while only the segments under it
 * change, so moving between tabs keeps the open tabs and their unsaved changes (the page under it draws
 * nothing). Another agent is another segment, and starts afresh.
 */
export default function AgentPageLayout({ children }: { children: ReactNode }) {
  usePageAPI('agents')
  const params = useParams()
  return (
    <MainLayout fullBleed>
      <AgentPage agentSegment={String(params?.agentId ?? '')} tab={parseAgentTab(params?.tab)} />
      {children}
    </MainLayout>
  )
}
