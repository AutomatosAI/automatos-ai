/**
 * Settings > Orchestrator, section 1: LLM Configuration (PRD-55) — Auto's model, thinking level,
 * sampling and the advanced sampling settings of the orchestrator (the Auto agent). Moved out
 * of SystemLLMSettingsTab.tsx (PRD-263 PR-1E-a) so each part fits the component length rule.
 * PRD-287 US-303: Auto's model is the closed field (auto-model-field.tsx), in place of the
 * provider and model dropdowns.
 * PRD-293 US-205: the thinking dial offers Off, Low, Medium and High, Off by default. It asks the
 * catalogue about Auto's model and is locked, with the reason, when the model does not reason.
 */

import React, { useEffect, useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Save, Brain, Zap, ChevronDown } from 'lucide-react'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { useModelPolicy } from '@/hooks/use-model-policy'
import { CURRENT_LOOKUP_LIMIT, fetchCatalogPage } from '@/components/models/catalog-query'
import { NO_FILTERS } from '@/components/models/model-types'
import type { CatalogAnswer } from '@/components/models/model-types'
import { currentFrom } from '@/components/models/use-current-model'
import { AutoModelField } from './auto-model-field'
import { ModelPolicyNotice } from './ModelPolicyNotice'
import {
  LLMConfig, LLMPatch, LLMValue, OrchestratorConfig, THINKING_HELP, THINKING_LEVELS, THINKING_UNSUPPORTED,
  ThinkingSupport, shownThinkingLevel,
} from './orchestrator-settings-config'

type LLMChange = (key: string, value: LLMValue) => void

interface OrchestratorLLMSectionProps {
  orchConfig: OrchestratorConfig | null
  saving: boolean
  onLLMChange: LLMChange
  onLLMPatch: LLMPatch
  onOrchChange: (key: string, value: string | boolean) => void
  onSave: () => void
  onReset: () => void
}

export function OrchestratorLLMSection(props: OrchestratorLLMSectionProps) {
  const {
    orchConfig, saving,
    onLLMChange, onLLMPatch, onOrchChange, onSave, onReset,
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
            <LLMAdvancedSettings orchConfig={orchConfig} onLLMChange={onLLMChange} />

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

/**
 * The dial's state for one catalogue answer about Auto's model: supported only when the catalogue
 * marks the model as one that reasons; unsupported when it marks it otherwise or does not list it
 * (the server then sends no level); unknown when the answer proves neither.
 */
export function thinkingSupport(answer: CatalogAnswer | null | undefined, modelId: string): ThinkingSupport {
  if (!modelId || !answer || !Array.isArray(answer.models)) return 'unknown'
  const current = currentFrom(answer, modelId)
  if (current.status === 'found') return current.model.supports_reasoning === true ? 'supported' : 'unsupported'
  return current.status === 'missing' ? 'unsupported' : 'unknown'
}

/**
 * Whether Auto's model takes a thinking level, read once per model from the catalogue's list read
 * (which finds a model outside the owner's limit too). A read that fails leaves the dial open:
 * the server still sends no level to a model the catalogue does not mark.
 */
function useThinkingSupport(llm?: LLMConfig): ThinkingSupport {
  const modelId = llm?.model_id?.trim() ?? ''
  const provider = llm?.provider?.trim() || null
  const key = `${provider ?? ''}|${modelId}`
  const [read, setRead] = useState<{ key: string; support: ThinkingSupport } | null>(null)

  useEffect(() => {
    if (!modelId) return
    let cancelled = false
    fetchCatalogPage({
      purpose: 'list', search: modelId, filters: NO_FILTERS, includeNoTools: true, provider,
      offset: 0, limit: CURRENT_LOOKUP_LIMIT,
    })
      .then((answer) => thinkingSupport(answer, modelId), () => 'unknown' as const)
      .then((support) => {
        if (!cancelled) setRead({ key, support })
      })
    return () => {
      cancelled = true
    }
  }, [key, modelId, provider])

  return read?.key === key ? read.support : 'unknown'
}

interface ThinkingLevelFieldProps {
  orchConfig: OrchestratorConfig | null
  onOrchChange: (key: string, value: string | boolean) => void
}

function ThinkingLevelField({ orchConfig, onOrchChange }: ThinkingLevelFieldProps) {
  const support = useThinkingSupport(orchConfig?.llm)
  const unsupported = support === 'unsupported'
  return (
    <div className="space-y-2">
      <Label className="flex items-center gap-1">Thinking Level <InlineHelp id="settings.llm.thinking_level" size="sm" /></Label>
      <Select
        value={shownThinkingLevel(orchConfig?.thinking_level, support)}
        onValueChange={(v) => onOrchChange('thinking_level', v)}
        disabled={unsupported}
      >
        <SelectTrigger aria-label="Thinking Level">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {Object.entries(THINKING_LEVELS).map(([value, label]) => (
            <SelectItem key={value} value={value}>{label}</SelectItem>
          ))}
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground" data-testid="thinking-level-note">
        {unsupported ? THINKING_UNSUPPORTED : THINKING_HELP}
      </p>
    </div>
  )
}

function LLMTuningFields({ orchConfig, onLLMChange, onOrchChange }: LLMTuningFieldsProps) {
  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
      <ThinkingLevelField orchConfig={orchConfig} onOrchChange={onOrchChange} />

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
  onLLMChange: LLMChange
}

function LLMAdvancedSettings({ orchConfig, onLLMChange }: LLMAdvancedSettingsProps) {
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
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
