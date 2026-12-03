/**
 * PRD-291 §4.3 — which component each tab is. The shell mounts a tab's component the first time the tab is
 * opened and keeps it mounted, hidden, while another tab is open, until the page shows another agent.
 */
import type { ComponentType } from 'react'

import type { AgentPageTab } from '@/lib/agents/agent-address'
import ActivityTab from './activity-tab'
import CapabilitiesTab from './capabilities-tab'
import GeneralTab from './general-tab'
import HeartbeatTab from './heartbeat-tab'
import ModelTab from './model-tab'
import PersonaTab from './persona-tab'
import ToolsTab from './tools-tab'

export interface AgentTabProps {
  /** True while this tab is the open one; a hidden tab may pause its polling. */
  readonly active: boolean
}

export const AGENT_TAB_COMPONENTS: Readonly<Record<AgentPageTab, ComponentType<AgentTabProps>>> = {
  general: GeneralTab,
  persona: PersonaTab,
  capabilities: CapabilitiesTab,
  model: ModelTab,
  tools: ToolsTab,
  heartbeat: HeartbeatTab,
  activity: ActivityTab,
}
