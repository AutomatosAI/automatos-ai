'use client'

/**
 * PRD-291 §4.2 and §4.9 — the frame both agent addresses share: the page's draft registry and leave guard
 * around the agent list (a column from 1280, a switcher above the content from 768 to 1279, a back arrow
 * below 768) and the content (the open agent, or the New agent form).
 *
 * The page is one for both styles (D12). In a full-bleed shell (Studio's, or any style on a phone) the
 * content scrolls inside its own column and the list's rows inside theirs; in Classic's padded desktop
 * shell the window scrolls and the list stays in view.
 */
import type { ReactNode } from 'react'

import { useWorkspace } from '@/components/workspace-provider'
import { usePinnedAgents } from '@/hooks/use-pinned-agents'
import type { Workspace } from '@/components/workspace-provider'
import { AgentList } from './agent-list'
import { AgentSwitcher } from './agent-switcher'
import { DraftProvider } from './draft/draft-registry'
import { LeaveGuard } from './draft/leave-guard'
import { useAgentListData } from './use-agent-page-data'
import type { AgentListData } from './use-agent-page-data'

/** The content column scrolls itself only where the shell gives it a definite height. */
const CONTENT_SCROLLS_IN_FULL_BLEED =
  '[.sh-fullbleed_&]:min-h-0 [.sh-fullbleed_&]:overflow-y-auto [[data-bleed]_&]:min-h-0 [[data-bleed]_&]:overflow-y-auto'

export interface AgentPageFrameData {
  readonly list: AgentListData
  /** The workspace's `canEdit`: false for a viewer (PRD-195). */
  readonly canEdit: boolean
  readonly role: Workspace['role'] | undefined
  readonly pinnedIds: readonly number[]
}

/** The reads the frame and the open agent share. */
export function useAgentPageFrameData(): AgentPageFrameData {
  const { workspace, canEdit } = useWorkspace()
  const { pinnedIds } = usePinnedAgents(workspace?.id?.toString() ?? '')
  const list = useAgentListData()
  return { list, canEdit, role: workspace?.role, pinnedIds }
}

export interface AgentPageFrameProps {
  readonly frame: AgentPageFrameData
  /** The open agent's number; null on the New agent form or an address that is not an agent. */
  readonly openAgentId: number | null
  /** The switcher's and the phone bar's title: the open agent's name, or "New agent". */
  readonly title: string
  /** The open agent's name in the leave question; '' when there is none. */
  readonly agentName: string
  readonly children: ReactNode
}

export function AgentPageFrame({ frame, openAgentId, title, agentName, children }: AgentPageFrameProps) {
  const body = { data: frame.list, openAgentId, pinnedIds: frame.pinnedIds }
  return (
    <DraftProvider>
      <LeaveGuard agentName={agentName}>
        <div className="flex min-h-0 w-full flex-1" data-testid="agent-page">
          <AgentList {...body} canEdit={frame.canEdit} className="hidden xl:flex" />
          <div className={`relative flex min-w-0 flex-1 flex-col ${CONTENT_SCROLLS_IN_FULL_BLEED}`} data-testid="agent-page-content">
            <AgentSwitcher {...body} title={title} canEdit={frame.canEdit} />
            {children}
          </div>
        </div>
      </LeaveGuard>
    </DraftProvider>
  )
}
