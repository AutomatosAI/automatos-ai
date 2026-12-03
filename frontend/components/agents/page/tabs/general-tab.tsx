'use client'

/**
 * PRD-291 §4.3 — the General tab: About this agent (name, job title, description, category, tags, written to
 * the page's settings form and saved by the page's Save), Facts with the agent id's Copy, Share to
 * Marketplace (asks once, in place), the agent's rooms where rooms are switched on (PRD-289), and Delete
 * agent at the foot with today's confirm. A viewer (US-108) reads every value as text, can Copy, and gets no
 * Share and no Delete.
 */
import { useWorkspace } from '@/components/workspace-provider'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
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
    <div className="flex flex-col gap-10" data-testid="agent-tab-general">
      <AboutFields canEdit={canEdit} />
      <FactsSection agent={agent} />
      {canEdit && <ShareSection agent={agent} savedCategory={saved.agent_type} />}
      {roomsOn && <RoomsSection agentId={agentId} active={active} />}
      {canEdit && <DeleteSection />}
    </div>
  )
}
