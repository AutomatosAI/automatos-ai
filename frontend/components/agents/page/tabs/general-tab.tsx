'use client'

/**
 * PRD-291 §4.3, §4.9a — the General tab: About this agent (name, job title, description, category, tags,
 * written to the page's settings form and saved by the page's Save) in the main column; in the side column,
 * in order, Facts with the agent id's Copy, Share to Marketplace (asks once, in place), the agent's rooms
 * where rooms are switched on (PRD-289), and Delete agent with today's confirm. A viewer (US-108) reads
 * every value as text, can Copy, and gets no Share and no Delete.
 */
import { useWorkspace } from '@/components/workspace-provider'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
import { TabColumns } from '@/components/shared/page/columns'
import { AboutFields } from './general/about-fields'
import { DeleteSection } from './general/delete-section'
import { FactsSection } from './general/facts-section'
import { RoomsSection } from './general/rooms-section'
import { ShareSection } from './general/share-section'
import type { AgentTabProps } from './tab-registry'

export default function GeneralTab({ active }: AgentTabProps) {
  const { agent, agentId, canEdit } = useAgentPage()
  const { saved } = useSettingsDraft()
  const roomsOn = useWorkspace().workspace?.rooms === true
  return (
    <div data-testid="agent-tab-general">
      <TabColumns
        main={<AboutFields canEdit={canEdit} />}
        side={(
          <>
            <FactsSection agent={agent} />
            {canEdit && <ShareSection agent={agent} savedCategory={saved.agent_type} />}
            {roomsOn && <RoomsSection agentId={agentId} active={active} />}
            {canEdit && <DeleteSection />}
          </>
        )}
      />
    </div>
  )
}
