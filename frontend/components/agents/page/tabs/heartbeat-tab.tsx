'use client'

/**
 * PRD-291 §4.3 — the Heartbeat tab: enable, interval, active hours, prompt, auto-act, report to, Run now
 * and the last result. The settings are one part of the page's Save; Run now and the reads are the tab's own.
 */
import { Activity } from 'lucide-react'

import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { useAgentPage } from '../agent-page-context'
import type { AgentTabProps } from './tab-registry'
import { HEARTBEAT_HINT, HEARTBEAT_TITLE } from './heartbeat/heartbeat-copy'
import { HeartbeatBody } from './heartbeat/heartbeat-body'
import { useHeartbeatReads } from './heartbeat/use-heartbeat-load'

export default function HeartbeatTab({ active }: AgentTabProps) {
  const { agentId, canEdit } = useAgentPage()
  const reads = useHeartbeatReads(agentId, active)
  return (
    <div data-testid="agent-tab-heartbeat">
      <Card className="bg-secondary/30 border-border/30">
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <Activity className="h-5 w-5 text-[hsl(var(--info))]" />
            {HEARTBEAT_TITLE}
          </CardTitle>
          <p className="text-sm text-muted-foreground">{HEARTBEAT_HINT}</p>
        </CardHeader>
        <CardContent>
          <HeartbeatBody agentId={agentId} canEdit={canEdit} reads={reads} />
        </CardContent>
      </Card>
    </div>
  )
}
