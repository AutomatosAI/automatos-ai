'use client'

/**
 * PRD-291 §4.2 — the agent page: the agent list | the open agent (head, cannot-run band, tab row, the open
 * tab, the Save bar). `/agents/new` uses the same frame with the New agent form in place of the agent.
 *
 * Tabs stay mounted: a tab's component is mounted the first time the person opens it and then kept,
 * hidden, while another tab is open, until the page shows another agent. A tab therefore keeps its own
 * state across tab switches, and a tab never opened has no unsaved changes.
 */
import { useEffect, useMemo, useState } from 'react'

import { TabBody } from '@/components/shared/page/columns'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { SaveBar } from '@/components/shared/page/draft/save-bar'
import { parseAgentId } from '@/lib/agents/agent-address'
import type { AgentPageTab } from '@/lib/agents/agent-address'
import { AGENT_SAVE_BAR_TEST_ID } from './agent-draft'
import { NEW_AGENT } from './agent-page-copy'
import { AgentPageProvider } from './agent-page-context'
import type { AgentPageContextValue } from './agent-page-context'
import { AgentPageFrame, useAgentPageFrameData } from './agent-page-frame'
import type { AgentPageFrameData } from './agent-page-frame'
import { AgentLoadFailed, AgentNotFound, AgentPageLoading } from './agent-page-states'
import type { PageAgent } from './agent-page-types'
import { AgentHead } from './agent-head'
import { AgentTabRow } from './agent-tab-row'
import { agentStatusOf, cannotRunReasons } from './cannot-run-model'
import { SettingsDraftProvider } from './draft/settings-draft'
import { NewAgentForm } from './new-agent-form'
import { AGENT_TAB_COMPONENTS } from './tabs/tab-registry'
import { useOpenAgent } from './use-agent-page-data'
import type { OpenAgentLoad } from './use-agent-page-data'

/** The tabs opened so far, the open one included: each stays mounted from its first opening. */
export function useOpenedTabs(tab: AgentPageTab): readonly AgentPageTab[] {
  const [opened, setOpened] = useState<readonly AgentPageTab[]>([tab])
  useEffect(() => {
    setOpened((prev) => (prev.includes(tab) ? prev : [...prev, tab]))
  }, [tab])
  return opened.includes(tab) ? opened : [...opened, tab]
}

function TabBodies({ agentId, tab }: { readonly agentId: number; readonly tab: AgentPageTab }) {
  const opened = useOpenedTabs(tab)
  const { dirtyAreas } = useDraft()
  return (
    <>
      <AgentTabRow agentId={agentId} tab={tab} dirtyTabs={dirtyAreas} />
      <TabBody>
        {opened.map((id) => {
          const Tab = AGENT_TAB_COMPONENTS[id]
          return (
            <div key={id} hidden={id !== tab} data-testid="agent-tab-panel" data-tab={id}>
              <Tab active={id === tab} />
            </div>
          )
        })}
      </TabBody>
    </>
  )
}

interface OpenAgentProps {
  readonly agent: PageAgent
  readonly modelRead: unknown
  readonly refetch: () => void
  readonly tab: AgentPageTab
  readonly frame: AgentPageFrameData
}

function OpenAgent({ agent, modelRead, refetch, tab, frame }: OpenAgentProps) {
  const { canEdit, role } = frame
  const read = frame.list.cannotRunRead
  const cannotRun = useMemo(() => cannotRunReasons(agent, read, { canEdit, role }), [agent, read, canEdit, role])
  const value = useMemo<Omit<AgentPageContextValue, 'navigate'>>(() => ({
    agentId: agent.id, agent, canEdit, tab, cannotRun, status: agentStatusOf(agent.status, cannotRun.length > 0), refetch,
  }), [agent, canEdit, tab, cannotRun, refetch])
  return (
    <AgentPageProvider value={value}>
      <SettingsDraftProvider agent={agent} modelRead={modelRead}>
        <div className="flex flex-1 flex-col" data-testid="agent-open">
          <AgentHead />
          <TabBodies agentId={agent.id} tab={tab} />
          <SaveBar canEdit={canEdit} testId={AGENT_SAVE_BAR_TEST_ID} />
        </div>
      </SettingsDraftProvider>
    </AgentPageProvider>
  )
}

function OpenAgentArea({ load, tab, frame }: { load: OpenAgentLoad; tab: AgentPageTab; frame: AgentPageFrameData }) {
  if (load.state === 'loading') return <AgentPageLoading />
  if (load.state === 'not-found') return <AgentNotFound />
  if (load.state === 'failed') return <AgentLoadFailed onRetry={load.retry} />
  return <OpenAgent key={load.agent.id} agent={load.agent} modelRead={load.modelRead} refetch={load.refetch} tab={tab} frame={frame} />
}

export interface AgentPageProps {
  /** The address's agent segment, as given (`'12'`; anything else is "not found"). */
  readonly agentSegment: string
  readonly tab: AgentPageTab
}

export function AgentPage({ agentSegment, tab }: AgentPageProps) {
  const agentId = parseAgentId(agentSegment)
  const frame = useAgentPageFrameData()
  const load = useOpenAgent(agentId, frame.list.agents)
  const name = load.state === 'ready' ? load.agent.name : ''
  return (
    <AgentPageFrame frame={frame} openAgentId={agentId} title={name} agentName={name}>
      <OpenAgentArea load={load} tab={tab} frame={frame} />
    </AgentPageFrame>
  )
}

/** `/agents/new`: the same frame, the New agent form in place of the open agent. */
export function NewAgentPage() {
  const frame = useAgentPageFrameData()
  return (
    <AgentPageFrame frame={frame} openAgentId={null} title={NEW_AGENT} agentName="">
      <TabBody>
        <NewAgentForm canEdit={frame.canEdit} />
      </TabBody>
    </AgentPageFrame>
  )
}
