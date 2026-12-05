/**
 * Orchestrator Settings Tab Component (PRD-55)
 * =============================================
 *
 * Expanded from "System LLM Settings" to full Orchestrator Soul Designer.
 * 4 sections:
 * 1. LLM Configuration (existing, enhanced with thinking level)
 * 2. Soul & Personality (NEW)
 * 3. Heartbeat (NEW)
 * 4. HARNESS — the weekly review of the agents (PRD-121; its mode, PRD-263)
 *
 * Each section is its own component and the state lives in
 * use-orchestrator-settings.ts (split for the component length rule, PRD-263 PR-1E-a).
 */

import React, { useState } from 'react'
import { Button } from '@/components/ui/button'
import { Save, Loader2 } from 'lucide-react'
import { HarnessSettingsSection } from './harness-settings-section'
import { OrchestratorHeartbeatSection } from './orchestrator-heartbeat-section'
import { OrchestratorLLMSection } from './orchestrator-llm-section'
import { savedThinkingLevel } from './orchestrator-settings-config'
import type { ThinkingSupport } from './orchestrator-settings-config'
import { OrchestratorSoulSection } from './orchestrator-soul-section'
import {
  useConnectedChannels,
  useLLMSave,
  useOrchestratorConfig,
  useOrchestratorHeartbeatRun,
  useOrchestratorSave,
} from './use-orchestrator-settings'

interface SystemLLMSettingsTabProps {
  saving?: boolean
}

export default function SystemLLMSettingsTab({ saving: externalSaving }: SystemLLMSettingsTabProps) {
  // Orchestrator config (from workspace.settings.orchestrator + Auto agent)
  const config = useOrchestratorConfig()
  const { orchConfig, orchLoading } = config

  // Heartbeat: connected channels, run now, last result
  const connectedChannels = useConnectedChannels()
  const heartbeatRun = useOrchestratorHeartbeatRun()

  // PRD-293 US-205: both saves send the level the dial shows, Off for a model that takes none, and
  // no level while the answer is unknown (savedThinkingLevel)
  const [thinkingSupport, setThinkingSupport] = useState<ThinkingSupport>('unknown')
  const thinkingLevel = savedThinkingLevel(orchConfig?.thinking_level, thinkingSupport)

  const llmSave = useLLMSave(orchConfig, config.setOrchConfig, thinkingLevel)
  const { orchSaving, handleSaveOrchestrator } = useOrchestratorSave(orchConfig, thinkingLevel)
  const saving = externalSaving ?? llmSave.selfSaving

  return (
    <div className="space-y-6">
      <OrchestratorLLMSection
        orchConfig={orchConfig}
        saving={saving}
        onLLMChange={config.handleLLMChange}
        onLLMPatch={config.handleLLMPatch}
        onOrchChange={config.handleOrchChange}
        onSave={llmSave.handleSaveLLM}
        onReset={llmSave.handleReset}
        onThinkingSupport={setThinkingSupport}
      />

      <OrchestratorSoulSection
        orchConfig={orchConfig}
        orchLoading={orchLoading}
        connectedChannels={connectedChannels}
        onOrchChange={config.handleOrchChange}
      />

      <OrchestratorHeartbeatSection
        orchConfig={orchConfig}
        onHeartbeatChange={config.handleHeartbeatChange}
        heartbeatRunning={heartbeatRun.heartbeatRunning}
        lastHeartbeatResult={heartbeatRun.lastHeartbeatResult}
        onRunNow={heartbeatRun.runHeartbeatNow}
      />

      <HarnessSettingsSection orchConfig={orchConfig} onHarnessChange={config.handleHarnessChange} />

      {/* Save Orchestrator Settings (Soul + Heartbeat + HARNESS) */}
      <div className="flex justify-end">
        <Button onClick={handleSaveOrchestrator} disabled={orchSaving || orchLoading}>
          {orchSaving ? (
            <Loader2 className="h-4 w-4 animate-spin mr-2" />
          ) : (
            <Save className="h-4 w-4 mr-2" />
          )}
          Save Orchestrator Settings
        </Button>
      </div>
    </div>
  )
}
