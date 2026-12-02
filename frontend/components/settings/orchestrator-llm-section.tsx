/**
 * Settings > Orchestrator, section 1: LLM Configuration (PRD-55) — provider, model,
 * thinking level, sampling and the advanced performance settings of the
 * orchestrator (the Auto agent). Moved out of SystemLLMSettingsTab.tsx (PRD-263
 * PR-1E-a) so each part fits the component length rule; markup unchanged.
 */

import React, { useMemo, useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Badge } from '@/components/ui/badge'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { Save, RotateCcw, Brain, Zap, ChevronDown, AlertCircle } from 'lucide-react'
import { InlineHelp } from '@/components/ui/help-tooltip'
import { useWorkspaceModels } from '@/hooks/use-model-api'
import { useModelPolicy } from '@/hooks/use-model-policy'
import {
  canonicalProvider,
  isModelAllowedByPolicy,
  MODEL_DISALLOWED_NOTICE,
  type ModelPolicy,
} from '@/lib/api/model-policy'
import { chatProviders, hostsVendorModels, useProviderRegistry } from '@/hooks/use-provider-registry'
import { ModelPolicyNotice } from './ModelPolicyNotice'
import { OrchestratorConfig, THINKING_LEVELS } from './orchestrator-settings-config'

type LLMChange = (key: string, value: string | number | string[] | null) => void
type LLMPatch = (patch: Record<string, string | number | string[] | null>) => void

interface OrchestratorModelOption {
  id?: number
  model_id: string
  display_name: string
  context_window: number
  is_free?: boolean
}

function modelMatchesProvider(model: any, effectiveProvider: string, isAggregator: boolean): boolean {
  if (!effectiveProvider) return true
  const want = canonicalProvider(effectiveProvider)
  if (model.serving_provider) return canonicalProvider(model.serving_provider) === want
  if (canonicalProvider(model.provider) === want) return true
  return isAggregator && (model.sourcing ?? model.tier) === 'aggregator'
}

function mergeLockedFallbackModels(
  filtered: OrchestratorModelOption[],
  policy: ModelPolicy,
): OrchestratorModelOption[] {
  if (!policy.locked || policy.allowed_models.length === 0) return filtered
  const present = new Set(filtered.map((m) => m.model_id))
  const missing = policy.allowed_models
    .filter((id) => !present.has(id))
    .map((id) => ({ model_id: id, display_name: id, context_window: 0 }))
  return [...filtered, ...missing]
}

/**
 * The installed models the selected provider serves, and the providers to pick from.
 * The tab calls it at mount, before its loading state, so the catalog loads as early
 * as it did when the tab was one component.
 */
export function useOrchestratorModelOptions(selectedProvider: string) {
  // Load workspace-installed models (same catalog agents use)
  const { data: allModels = [], isLoading: modelsLoading } = useWorkspaceModels()
  const policy = useModelPolicy()
  const effectiveProvider = policy.locked && policy.provider ? policy.provider : selectedProvider

  // PRD-236 / PRD-284 US-302: providers come from the backend registry and are
  // filtered to the install's locked provider when the model lock is active.
  const registry = useProviderRegistry()
  const providerOptions = useMemo(() => {
    const all = chatProviders(registry)
    if (policy.locked && policy.provider) {
      return all.filter((p) => canonicalProvider(p.slug) === policy.provider)
    }
    return all
  }, [registry, policy.locked, policy.provider])

  const availableModels = useMemo(() => {
    const list = Array.isArray(allModels) ? allModels : []
    const isAggregator = hostsVendorModels(registry, effectiveProvider)
    const filtered = list.filter((model: any) =>
      modelMatchesProvider(model, effectiveProvider, isAggregator)
      && isModelAllowedByPolicy(policy, model.serving_provider || model.provider, model.model_id),
    )
    return mergeLockedFallbackModels(filtered, policy)
  }, [allModels, effectiveProvider, registry, policy])

  return {
    selectedProvider: effectiveProvider,
    providerOptions,
    availableModels,
    modelsLoading,
    policy,
  }
}

type ModelOptions = ReturnType<typeof useOrchestratorModelOptions>

interface OrchestratorLLMSectionProps {
  orchConfig: OrchestratorConfig | null
  modelOptions: ModelOptions
  formData: Record<string, string>
  saving: boolean
  onLLMChange: LLMChange
  onLLMPatch?: LLMPatch
  onOrchChange: (key: string, value: string | boolean) => void
  onInputChange: (key: string, value: string) => void
  onSave: () => void
  onReset: () => void
}

function isStoredOrchestratorDisallowed(
  orchConfig: OrchestratorConfig | null,
  policy: ModelPolicy,
): boolean {
  if (!policy.locked || !orchConfig?.llm) return false
  const { provider, model_id } = orchConfig.llm
  if (!provider && !model_id) return false
  if (policy.provider && canonicalProvider(provider) !== policy.provider) return true
  if (model_id && !isModelAllowedByPolicy(policy, provider, model_id)) return true
  return false
}

export function OrchestratorLLMSection(props: OrchestratorLLMSectionProps) {
  const {
    orchConfig, modelOptions, formData, saving,
    onLLMChange, onLLMPatch, onOrchChange, onInputChange, onSave, onReset,
  } = props
  const [llmOpen, setLlmOpen] = useState(true)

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
                    This workspace&apos;s Auto: provider, model and performance. Reset returns it to the platform default an admin sets.
                  </CardDescription>
                </div>
              </div>
              <ChevronDown className={`h-5 w-5 transition-transform ${llmOpen ? 'rotate-180' : ''}`} />
            </div>
          </CardHeader>
        </CollapsibleTrigger>
        <CollapsibleContent>
          <CardContent className="space-y-6">
            <ModelPolicyNotice locked={modelOptions.policy.locked} policy={modelOptions.policy} />
            <LLMProviderModelFields
              orchConfig={orchConfig}
              modelOptions={modelOptions}
              onLLMChange={onLLMChange}
              onLLMPatch={onLLMPatch}
            />
            <LLMTuningFields orchConfig={orchConfig} onLLMChange={onLLMChange} onOrchChange={onOrchChange} />
            <LLMAdvancedSettings
              orchConfig={orchConfig}
              formData={formData}
              onLLMChange={onLLMChange}
              onInputChange={onInputChange}
            />

            {/* LLM Save */}
            <div className="flex justify-end gap-2">
              <Button variant="outline" size="sm" onClick={onReset} disabled={saving}>
                <RotateCcw className="h-4 w-4 mr-2" />
                Reset
              </Button>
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

interface LLMProviderModelFieldsProps {
  orchConfig: OrchestratorConfig | null
  modelOptions: ModelOptions
  onLLMChange: LLMChange
  onLLMPatch?: LLMPatch
}

function LLMProviderModelFields({ orchConfig, modelOptions, onLLMChange, onLLMPatch }: LLMProviderModelFieldsProps) {
  const { selectedProvider, providerOptions, availableModels, modelsLoading, policy } = modelOptions
  const effectiveProvider = policy.locked && policy.provider
    ? policy.provider
    : (orchConfig?.llm?.provider || '')
  const storedDisallowed = isStoredOrchestratorDisallowed(orchConfig, policy)
  const storedModel = orchConfig?.llm?.model_id || ''
  const displayedModel = storedDisallowed ? '' : storedModel

  const handleModelPick = (modelId: string) => {
    if (policy.locked && policy.provider) {
      if (onLLMPatch) {
        onLLMPatch({ provider: policy.provider, model_id: modelId })
      } else {
        onLLMChange('provider', policy.provider)
        onLLMChange('model_id', modelId)
      }
      return
    }
    onLLMChange('model_id', modelId)
  }

  return (
    <div className="space-y-4">
      {storedDisallowed && (
        <div
          role="alert"
          data-testid="orchestrator-model-disallowed"
          className="flex items-start gap-2 rounded-lg border border-[hsl(var(--warning))]/20 bg-[hsl(var(--warning))]/10 p-2.5 text-xs text-[hsl(var(--warning))]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            {MODEL_DISALLOWED_NOTICE}{' '}
            (<span className="font-mono">{storedModel || 'unset'}</span>
            {orchConfig?.llm?.provider ? ` via ${orchConfig.llm.provider}` : ''})
          </span>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="space-y-2">
          <Label htmlFor="llm_provider" className="flex items-center gap-1">LLM Provider <InlineHelp id="settings.llm.provider" size="sm" /></Label>
          <Select
            value={effectiveProvider}
            onValueChange={(value) => onLLMChange('provider', value)}
            disabled={policy.locked && Boolean(policy.provider)}
          >
            <SelectTrigger>
              <SelectValue placeholder="Select LLM provider" />
            </SelectTrigger>
            <SelectContent>
              {providerOptions.map((p) => (
                <SelectItem key={p.slug} value={p.slug}>
                  {p.label}
                  {/* PRD-285 US-303: your own model server costs nothing per call, but it is no "free tier". */}
                  {p.free && p.kind !== 'own' ? ' (free tier)' : ''}
                </SelectItem>
              ))}
              {!policy.locked && <SelectItem value="local">Local Model</SelectItem>}
            </SelectContent>
          </Select>
          {!effectiveProvider && (
            <Badge variant="destructive" className="text-xs">Required</Badge>
          )}
        </div>

        <div className="space-y-2">
          <Label htmlFor="llm_model" className="flex items-center gap-1">LLM Model <InlineHelp id="settings.llm.model" size="sm" /></Label>
          <Select
            value={displayedModel}
            onValueChange={handleModelPick}
            disabled={modelsLoading || !selectedProvider}
          >
            <SelectTrigger>
              <SelectValue placeholder={
                modelsLoading
                  ? "Loading models..."
                  : !selectedProvider
                    ? "Select provider first"
                    : "Select model"
              } />
            </SelectTrigger>
            <SelectContent>
              {availableModels.length > 0 ? (
                availableModels.map((model: OrchestratorModelOption) => (
                  <SelectItem key={model.id ?? model.model_id} value={model.model_id}>
                    {model.display_name}{model.is_free ? ' · free' : ''}
                    {model.context_window >= 100000 && ` (${(model.context_window / 1000).toFixed(0)}K context)`}
                  </SelectItem>
                ))
              ) : (
                !modelsLoading && selectedProvider && (
                  <SelectItem value="__no_models__" disabled>No models available for {selectedProvider}</SelectItem>
                )
              )}
            </SelectContent>
          </Select>
        </div>
      </div>
    </div>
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
