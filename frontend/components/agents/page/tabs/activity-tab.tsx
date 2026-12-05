'use client'

/**
 * PRD-291 §4.3 (US-104) — the Activity tab, read-only for everyone (it has no draft part): Summary, Tasks and Usage
 * from the performance read; Recent activity from the run feed filtered by agent (D13); Reports; and, only where
 * rooms are switched on, Asks (D17) and Replies in rooms (US-307, D24). Each section reads on its own, so one that fails says so with Retry and leaves
 * the others standing.
 *
 * Polling pauses while the tab is hidden: the sections (and so their reads and polls) are mounted only while the
 * tab is the open one. What the person chose (how many pages of activity and of reports) is kept here, and the read
 * cache keeps the answers, so coming back shows them at once.
 *
 * §4.9a (US-405), laid out from the tab's own width with no side column: the numbers in one wrapping row; Recent
 * activity beside Reports; and, where rooms are on, Asks beside Replies in rooms. Each pair stacks, in that order,
 * when the tab cannot give each section 26rem.
 */
import { useState } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import { useAgentPage } from '../agent-page-context'
import { TabPair } from '@/components/shared/page/columns'
import { AsksSection } from './activity/asks-section'
import { PerformanceSections } from './activity/performance-sections'
import { RecentActivity } from './activity/recent-activity'
import { RepliesSection } from './activity/replies-section'
import { ReportsSection } from './activity/reports-section'
import type { AgentTabProps } from './tab-registry'

export default function ActivityTab({ active }: AgentTabProps) {
  const { agentId } = useAgentPage()
  const roomsOn = useWorkspace().workspace?.rooms === true
  const [feedPages, setFeedPages] = useState(1)
  const [reportPages, setReportPages] = useState(1)

  return (
    <div className="flex flex-col gap-8" data-testid="agent-tab-activity">
      {active && (
        <>
          <PerformanceSections agentId={agentId} />
          <TabPair>
            <RecentActivity agentId={agentId} pages={feedPages} onMore={() => setFeedPages((n) => n + 1)} />
            <ReportsSection agentId={agentId} pages={reportPages} onMore={() => setReportPages((n) => n + 1)} />
          </TabPair>
          {roomsOn && (
            <TabPair>
              <AsksSection agentId={agentId} />
              <RepliesSection agentId={agentId} />
            </TabPair>
          )}
        </>
      )}
    </div>
  )
}
