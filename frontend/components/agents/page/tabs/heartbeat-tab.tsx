'use client'

/**
 * PRD-291 §4.3 — the Heartbeat tab: enable, interval, active hours, prompt, auto-act, report to, Run now
 * and the last result. The settings are one part of the page's Save; Run now and the reads are the tab's own.
 * §4.9a: the settings are the main column, in the tab's card; Run now and the last result are the side
 * column (`heartbeat/heartbeat-layout.tsx`).
 */
import { useAgentPage } from '../agent-page-context'
import type { AgentTabProps } from './tab-registry'
import { HeartbeatBody } from './heartbeat/heartbeat-body'
import { useHeartbeatReads } from './heartbeat/use-heartbeat-load'

export default function HeartbeatTab({ active }: AgentTabProps) {
  const { agentId, canEdit } = useAgentPage()
  const reads = useHeartbeatReads(agentId, active)
  return (
    <div data-testid="agent-tab-heartbeat">
      <HeartbeatBody agentId={agentId} canEdit={canEdit} reads={reads} />
    </div>
  )
}
