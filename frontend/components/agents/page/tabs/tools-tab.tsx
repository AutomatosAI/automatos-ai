'use client'

/**
 * PRD-291 §4.3 — the Tools tab: the PRD-286 picker. A tick changes the page's settings form
 * (`assigned_tools`); the page's Save sends it as `tool_ids` with the agent's update. This tab calls nothing.
 * §4.9a (US-405): no side column; the picker's `wide` lays the apps out as tiles that fill the tab's width.
 * PRD-315 6.4: the apps the agent has are first; the other apps, the modules and the telemetry sources are in cards
 * that start closed, each saying in a line what it holds.
 */
import { useMemo } from 'react'

import { AgentToolsPicker } from '@/components/agents/tools-picker/agent-tools-picker'
import { agentToolsOf } from '@/components/agents/tools-picker/agent-tool'
import { OpenCloseAll, SettingsCard } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { AgentConnectorsMcpSection } from './tools/agent-connectors-mcp-section'
import { AgentModulesSection } from './tools/agent-modules-section'
import { AgentTelemetryDatasourcesSection } from './tools/agent-telemetry-datasources-section'
import { TOOLS_HINT, TOOLS_TITLE } from './tools/tools-copy'

const APPS_CARD = 'apps'
const INTEGRATIONS_CARD = 'integrations'
const MODULES_CARD = 'modules'
const TELEMETRY_CARD = 'telemetry'
/** The cards that open and close: the apps the agent does not have, integrations, and the two lists below. */
const CARDS: readonly string[] = [APPS_CARD, INTEGRATIONS_CARD, MODULES_CARD, TELEMETRY_CARD]
/** The name their state is kept under in this browser. */
const KEPT_AS = 'agent.tools'

export default function ToolsTab() {
  const { agent, canEdit } = useAgentPage()
  const { form, saved, dirtyFields, setField, updateToolIds, setAppAccessMode } = useSettingsDraft()
  const agentTools = useMemo(() => agentToolsOf(agent.raw), [agent.raw])
  const cards = useCardState(CARDS, 'closed', KEPT_AS)
  return (
    <div data-testid="agent-tab-tools" className="space-y-4">
      <OpenCloseAll cards={cards} />
      <SettingsCard
        alwaysOpen
        title={TOOLS_TITLE}
        description={<span className={`block ${READABLE_CLASS}`} data-testid="tools-hint">{TOOLS_HINT}</span>}
        unsaved={dirtyFields.includes('assigned_tools') || dirtyFields.includes('app_access_mode')}
      >
        <div className="pb-3 pt-2">
          <AgentToolsPicker
            selectedIds={form.assigned_tools}
            onChange={updateToolIds}
            agentTools={agentTools}
            fold={{ savedIds: saved.assigned_tools, opening: cards.bind(APPS_CARD) }}
            wide
            readOnly={!canEdit}
            appAccessMode={form.app_access_mode}
            savedAppAccessMode={saved.app_access_mode}
            onAppAccessModeChange={setAppAccessMode}
          />
        </div>
      </SettingsCard>
      <AgentConnectorsMcpSection agentId={agent.id} opening={cards.bind(INTEGRATIONS_CARD)} />
      <AgentModulesSection
        selectedIds={form.modules ?? []}
        onChange={(next) => setField('modules', next)}
        readOnly={!canEdit}
        isAuto={agent.is_system_agent}
        opening={cards.bind(MODULES_CARD)}
        unsaved={dirtyFields.includes('modules')}
      />
      <AgentTelemetryDatasourcesSection
        selectedIds={form.telemetry_datasources ?? []}
        onChange={(next) => setField('telemetry_datasources', next)}
        readOnly={!canEdit}
        isAuto={agent.is_system_agent}
        opening={cards.bind(TELEMETRY_CARD)}
        unsaved={dirtyFields.includes('telemetry_datasources')}
      />
    </div>
  )
}
