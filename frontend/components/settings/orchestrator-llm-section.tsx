/**
 * Settings > Orchestrator, section 1: LLM Configuration (PRD-55) — Auto's model, thinking level,
 * sampling and the advanced performance settings of the orchestrator (the Auto agent). Moved out
 * of SystemLLMSettingsTab.tsx (PRD-263 PR-1E-a) so each part fits the component length rule.
 * PRD-287 US-303: Auto's model is the closed field (auto-model-field.tsx), in place of the
 * provider and model dropdowns.
 */

import React, { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Save, Brain, Zap, ChevronDown } from 'lucide-react'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { useModelPolicy } from '@/hooks/use-model-policy'
import { AutoModelField } from './auto-model-field'
import { ModelPolicyNotice } from './ModelPolicyNotice'
import { LLMPatch, LLMValue, OrchestratorConfig, THINKING_LEVELS } from './orchestrator-settings-config'

type LLMChange = (key: string, value: LLMValue) => void

interface OrchestratorLLMSectionProps {
  orchConfig: OrchestratorConfig | null
  formData: Record<string, string>
  saving: boolean
  onLLMChange: LLMChange
  onLLMPatch: LLMPatch
  onOrchChange: (key: string, value: string | boolean) => void
  onInputChange: (key: string, value: string) => void
  onSave: () => void
  onReset: () => void
}

export function OrchestratorLLMSection(props: OrchestratorLLMSectionProps) {
  const {
    orchConfig, formData, saving,
    onLLMChange, onLLMPatch, onOrchChange, onInputChange, onSave, onReset,
  } = props
  const [llmOpen, setLlmOpen] = useState(true)
  const policy = useModelPolicy()

  return (
    <Collapsible open={llmOpen} onOpenChange={setLlmOpen}>
      <Card>
        <CollapsibleTrigger asChild>
          <CardHeader className="cursor-pointer hover:bg-muted/50 transition-colors">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Brain className="h-5 w-5" />
                <div>
                  <CardTitle>LLM Configuration</CardTitle>
                  <CardDescription>
                    This workspace&apos;s Auto: its model and performance. Reset returns it to the default model an admin sets for this install.
                  </CardDescription>
                </div>
              </div>
              <ChevronDown className={`h-5 w-5 transition-transform ${llmOpen ? 'rotate-180' : ''}`} />
            </div>
          </CardHeader>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <CardContent className="space-y-6">
            <ModelPolicyNotice locked={policy.locked} policy={policy} />
            <AutoModelField llm={orchConfig?.llm} onLLMPatch={onLLMPatch} onReset={onReset} saving={saving} />
            <LLMTuningFields orchConfig={orchConfig} onLLMChange={onLLMChange} onOrchChange={onOrchChange} />
            <LLMAdvancedSettings
              orchConfig={orchConfig}
              formData={formData}
              onLLMChange={onLLMChange}
              onInputChange={onInputChange}
            />

            {/* LLM Save */}
            <div className="flex justify-end gap-2">
              <Button size="sm" onClick={onSave} disabled={saving}>
                <Save className="h-4 w-4 mr-2" />
                Save LLM Settings
              </Button>
            </div>
          </CardContent>
        </CollapsibleContent>
      </Card>
    </Collapsible>
  )
}

interface LLMTuningFieldsProps {
  orchConfig: OrchestratorConfig | null
  onLLMChange: LLMChange
  onOrchChange: (key: string, value: string | boolean) => void
}

function LLMTuningFields({ orchConfig, onLLMChange, onOrchChange }: LLMTuningFieldsProps) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
      <div className="space-y-2">
        <Label className="flex items-center gap-1">Thinking Level <InlineHelp id="settings.llm.thinking_level" size="sm" /></Label>
        <Select
          value={orchConfig?.thinking_level || 'medium'}
          onValueChange={(v) => onOrchChange('thinking_level', v)}
        >
          <SelectTrigger>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {Object.entries(THINKING_LEVELS).map(([value, label]) => (
              <SelectItem key={value} value={value}>{label}</SelectItem>
            ))}
          </SelectContent>
        </Select>
        <p className="text-xs text-muted-foreground">Extended reasoning budget</p>
      </div>

      <div className="space-y-2">
        <Label htmlFor="llm_temperature" className="flex items-center gap-1">Temperature <InlineHelp id="settings.llm.temperature" size="sm" /></Label>
        <Input
          id="llm_temperature"
          type="number"
          step="0.1"
          min="0"
          max="2"
          value={orchConfig?.llm?.temperature ?? ''}
          onChange={(e) => onLLMChange('temperature', parseFloat(e.target.value) || 0)}
          placeholder="0.7"
        />
        <p className="text-xs text-muted-foreground">0 = deterministic, 2 = creative</p>
      </div>

      <div className="space-y-2">
        <Label htmlFor="llm_max_tokens" className="flex items-center gap-1">Max Tokens <InlineHelp id="settings.llm.max_tokens" size="sm" /></Label>
        <Input
          id="llm_max_tokens"
          type="number"
          min="1"
          max="32000"
          value={orchConfig?.llm?.max_tokens ?? ''}
          onChange={(e) => onLLMChange('max_tokens', parseInt(e.target.value) || 0)}
          placeholder="4000"
        />
        <p className="text-xs text-muted-foreground">Max tokens in response</p>
      </div>
    </div>
  )
}

interface LLMAdvancedSettingsProps {
  orchConfig: OrchestratorConfig | null
  formData: Record<string, string>
  onLLMChange: LLMChange
  onInputChange: (key: string, value: string) => void
}

function LLMAdvancedSettings({ orchConfig, formData, onLLMChange, onInputChange }: LLMAdvancedSettingsProps) {
  return (
    <Collapsible>
      <CollapsibleTrigger asChild>
        <Button variant="ghost" size="sm" className="gap-2">
          <Zap className="h-4 w-4" />
          Advanced Performance Settings
          <ChevronDown className="h-3 w-3" />
        </Button>
      </CollapsibleTrigger>
      <CollapsibleContent className="mt-3">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Request Timeout (seconds) <InlineHelp id="settings.llm.timeout" size="sm" /></Label>
            <Input
              type="number" min="5" max="300"
              value={orchConfig?.llm?.timeout ?? 180}
              onChange={(e) => onLLMChange('timeout', parseInt(e.target.value) || null)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Retry Attempts <InlineHelp id="settings.llm.retry_attempts" size="sm" /></Label>
            <Input
              type="number" min="0" max="5"
              value={formData.llm_retry_attempts || '3'}
              onChange={(e) => onInputChange('llm_retry_attempts', e.target.value)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Concurrent Requests <InlineHelp id="settings.llm.concurrent_requests" size="sm" /></Label>
            <Input
              type="number" min="1" max="10"
              value={formData.llm_concurrent_requests || '5'}
              onChange={(e) => onInputChange('llm_concurrent_requests', e.target.value)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Cache TTL (seconds) <InlineHelp id="settings.llm.cache_ttl" size="sm" /></Label>
            <Input
              type="number" min="0" max="3600"
              value={formData.llm_cache_ttl || '300'}
              onChange={(e) => onInputChange('llm_cache_ttl', e.target.value)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Top P <InlineHelp id="settings.llm.top_p" size="sm" /></Label>
            <Input
              type="number" step="0.1" min="0" max="1"
              value={orchConfig?.llm?.top_p ?? 1}
              onChange={(e) => onLLMChange('top_p', parseFloat(e.target.value) || 0)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Frequency Penalty <InlineHelp id="settings.llm.frequency_penalty" size="sm" /></Label>
            <Input
              type="number" step="0.1" min="-2" max="2"
              value={orchConfig?.llm?.frequency_penalty ?? 0}
              onChange={(e) => onLLMChange('frequency_penalty', parseFloat(e.target.value) || 0)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Presence Penalty <InlineHelp id="settings.llm.presence_penalty" size="sm" /></Label>
            <Input
              type="number" step="0.1" min="-2" max="2"
              value={orchConfig?.llm?.presence_penalty ?? 0}
              onChange={(e) => onLLMChange('presence_penalty', parseFloat(e.target.value) || 0)}
            />
          </div>
          <div className="space-y-2">
            <Label className="flex items-center gap-1">Stop Sequences <InlineHelp id="settings.llm.stop_sequences" size="sm" /></Label>
            <Input
              value={(orchConfig?.llm?.stop || []).join(', ')}
              onChange={(e) => {
                const val = e.target.value
                const sequences = val ? val.split(',').map((s: string) => s.trim()).filter(Boolean) : null
                onLLMChange('stop', sequences)
              }}
              placeholder="\n\n, ###, END"
            />
          </div>
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
