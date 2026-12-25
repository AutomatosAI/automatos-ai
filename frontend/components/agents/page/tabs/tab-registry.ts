/**
 * PRD-291 §4.3 — which component each tab is. The shell mounts a tab's component the first time the tab is
 * opened and keeps it mounted, hidden, while another tab is open, until the page shows another agent. Each tab is
 * its own download, fetched on that first opening, so the New agent form, which draws no tab, loads none.
 */
import type { ComponentType } from 'react'
import dynamic from 'next/dynamic'

import type { AgentPageTab } from '@/lib/agents/agent-address'
import { TabLoading } from './tab-loading'

export interface AgentTabProps {
  /** True while this tab is the open one; a hidden tab may pause its polling. */
  readonly active: boolean
}

export const AGENT_TAB_COMPONENTS: Readonly<Record<AgentPageTab, ComponentType<AgentTabProps>>> = {
  general: dynamic<AgentTabProps>(() => import('./general-tab'), { loading: TabLoading }),
  persona: dynamic<AgentTabProps>(() => import('./persona-tab'), { loading: TabLoading }),
  capabilities: dynamic<AgentTabProps>(() => import('./capabilities-tab'), { loading: TabLoading }),
  model: dynamic<AgentTabProps>(() => import('./model-tab'), { loading: TabLoading }),
  tools: dynamic<AgentTabProps>(() => import('./tools-tab'), { loading: TabLoading }),
  heartbeat: dynamic<AgentTabProps>(() => import('./heartbeat-tab'), { loading: TabLoading }),
  activity: dynamic<AgentTabProps>(() => import('./activity-tab'), { loading: TabLoading }),
}
