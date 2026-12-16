'use client'

/**
 * PRD-291 §4.3 — the Tools tab: the PRD-286 picker. A tick changes the page's settings form
 * (`assigned_tools`); the page's Save sends it as `tool_ids` with the agent's update. This tab calls nothing.
 * §4.9a (US-405): no side column; the picker's `wide` lays the apps out as tiles that fill the tab's width.
 */
import { useMemo } from 'react'
import { Wrench } from 'lucide-react'

import { AgentToolsPicker } from '@/components/agents/tools-picker/agent-tools-picker'
import { agentToolsOf } from '@/components/agents/tools-picker/agent-tool'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { AgentModulesSection } from './tools/agent-modules-section'
import { AgentTelemetryDatasourcesSection } from './tools/agent-telemetry-datasources-section'
import { TOOLS_HINT, TOOLS_TITLE } from './tools/tools-copy'

export default function ToolsTab() {
  const { agent, canEdit } = useAgentPage()
  const { form, setField, updateToolIds } = useSettingsDraft()
  const agentTools = useMemo(() => agentToolsOf(agent.raw), [agent.raw])
  return (
    <div data-testid="agent-tab-tools" className="space-y-4">
      <Card className="bg-secondary/30 border-border/30">
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <Wrench className="h-5 w-5 text-[hsl(var(--info))]" />
            {TOOLS_TITLE}
          </CardTitle>
          <p className={`text-sm text-muted-foreground ${READABLE_CLASS}`} data-testid="tools-hint">{TOOLS_HINT}</p>
        </CardHeader>
        <CardContent>
          <AgentToolsPicker
            selectedIds={form.assigned_tools}
            onChange={updateToolIds}
            agentTools={agentTools}
            wide
            readOnly={!canEdit}
          />
        </CardContent>
      </Card>
      <AgentModulesSection
        selectedIds={form.modules ?? []}
        onChange={(next) => setField('modules', next)}
        readOnly={!canEdit}
        isAuto={agent.is_system_agent}
      />
      <AgentTelemetryDatasourcesSection
        selectedIds={form.telemetry_datasources ?? []}
        onChange={(next) => setField('telemetry_datasources', next)}
        readOnly={!canEdit}
        isAuto={agent.is_system_agent}
      />
    </div>
  )
}
