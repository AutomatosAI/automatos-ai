/**
 * LLM Tier Card (PRD-136)
 * =======================
 *
 * Generic, canonical-schema card for one of the 3 LLM tiers:
 *   - orchestrator_llm  (Auto — the brain)
 *   - system_llm        (background workers — codegraph, RAG, memory, etc.)
 *   - embeddings        (RAG/memory/search vectors)
 *
 * Renders fields directly from system_settings rows. Tooltips come from
 * each row's `description`. The two chat tiers choose their model with the
 * closed field (PRD-287 US-303, tier-model-field.tsx): it stands in for the
 * "provider" and "model" rows. Otherwise field kind is driven by `value_type`:
 *   string  → <Input type="text"> (or <Select> for the embeddings "provider"/"model")
 *   integer → <Input type="number">
 *   float   → <Input type="number" step="0.1">
 *   boolean → <Switch>
 *
 * Only one shape exists. No per-tier custom logic — the seed defines
 * which keys live in basic vs advanced via TIER_FIELD_GROUPS below.
 */

import React, { useEffect, useMemo, useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { ChevronDown, Save, RotateCcw, Loader2 } from 'lucide-react'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { HelpCircle } from 'lucide-react'
import { SystemSetting } from '@/lib/api/system-settings'
import type { ModelPolicy } from '@/lib/api/model-policy'
import { useModelPolicy } from '@/hooks/use-model-policy'
import { ModelPolicyNotice } from './ModelPolicyNotice'
import { OWN_SERVER_LABEL, OWN_SERVER_PROVIDER } from './own-server/own-server-types'
import { TIER_MODEL_KEYS, TierModelField, tierModelPurpose } from './tier-model-field'

const LLM_BASIC = ['provider', 'model', 'temperature', 'max_tokens'] as const
const EMBEDDINGS_BASIC = ['provider', 'model', 'dimensions', 'chunk_size'] as const

const TIER_FIELD_GROUPS: Record<string, { basic: string[]; order: string[] }> = {
  orchestrator_llm: {
    basic: [...LLM_BASIC],
    order: ['provider', 'model', 'temperature', 'max_tokens', 'top_p', 'frequency_penalty', 'presence_penalty', 'timeout_seconds', 'max_retries'],
  },
  system_llm: {
    basic: [...LLM_BASIC],
    order: ['provider', 'model', 'temperature', 'max_tokens', 'top_p', 'frequency_penalty', 'presence_penalty', 'timeout_seconds', 'max_retries'],
  },
  embeddings: {
    basic: [...EMBEDDINGS_BASIC],
    order: ['provider', 'model', 'dimensions', 'chunk_size', 'chunk_overlap', 'max_seq_length', 'vector_store_type', 'cache_dir', 'rerank_enabled', 'rerank_model'],
  },
}

// PRD-284 US-302: embeddings include Bedrock and S3 Vectors for enterprise.
// PRD-285: the embeddings provider's options are the ones the backend hands out
// on the setting row (validation_rules.options): it leaves out huggingface_local
// where that embedder cannot load (D-10). This list is used only when a row
// carries none.
export const EMBEDDING_PROVIDER_OPTIONS = [
  'openrouter',
  'openai',
  'google',
  'cohere',
  'bedrock',
  'own_server',
  'huggingface_local',
  'huggingface_api',
  'disabled',
]

export const VECTOR_STORE_OPTIONS = ['pgvector', 's3vectors', 'faiss', 'chroma', 'pinecone', 'weaviate']

interface LLMTierCardProps {
  category: 'orchestrator_llm' | 'system_llm' | 'embeddings'
  title: string
  description: string
  icon: React.ComponentType<{ className?: string }>
  settings: SystemSetting[]
  onSave: (updates: Record<string, string>) => Promise<void> | void
  onReset: () => Promise<void> | void
  saving: boolean
  modelPolicy?: ModelPolicy
}

function FieldTooltip({ description }: { description: string | null }) {
  if (!description) return null
  return (
    <TooltipProvider delayDuration={200}>
      <Tooltip>
        <TooltipTrigger asChild>
          <HelpCircle className="h-3.5 w-3.5 text-muted-foreground hover:text-foreground cursor-help" />
        </TooltipTrigger>
        <TooltipContent side="top" className="max-w-xs">
          <p className="text-xs">{description}</p>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )
}

function humanizeKey(key: string): string {
  return key
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

function offeredOptions(setting: SystemSetting): string[] | null {
  const options = setting.validation_rules?.options
  if (!Array.isArray(options) || options.length === 0) return null
  return options.every((opt) => typeof opt === 'string') ? (options as string[]) : null
}

/** The embeddings provider's options (the chat tiers choose provider and model with the closed field). */
function providerOptionsFor(policy: ModelPolicy, setting: SystemSetting): string[] {
  if (policy.locked && policy.provider) return [policy.provider]
  return withStoredValue(offeredOptions(setting) ?? EMBEDDING_PROVIDER_OPTIONS, setting.value)
}

/**
 * The options, plus the stored value when they leave it out (an install already on
 * huggingface_local where its library is missing), so the control never shows blank.
 */
function withStoredValue(options: string[], stored: string | null): string[] {
  const value = (stored ?? '').trim()
  return value && !options.includes(value) ? [...options, value] : options
}

/**
 * A provider option's text: the slug as before, except `own_server`, which reads "Your own model
 * server" (PRD-285 US-303). The option's value stays the slug.
 */
function providerOptionLabel(slug: string): string {
  return slug === OWN_SERVER_PROVIDER ? OWN_SERVER_LABEL : slug
}

/** The embeddings model under the install lock: the lock's own, and nothing else. */
function lockedEmbeddingModel(policy: ModelPolicy): string[] | null {
  return policy.locked && policy.embedding_model ? [policy.embedding_model] : null
}

function SelectField(props: {
  id: string
  labelEl: React.ReactNode
  value: string
  placeholder: string
  options: string[]
  disabled?: boolean
  optionLabel?: (opt: string) => string
  onChange: (next: string) => void
}) {
  return (
    <div className="space-y-2" key={props.id}>
      {props.labelEl}
      <Select value={props.value} onValueChange={props.onChange} disabled={props.disabled}>
        <SelectTrigger id={props.id}><SelectValue placeholder={props.placeholder} /></SelectTrigger>
        <SelectContent>
          {props.options.map((opt) => (
            <SelectItem key={opt} value={opt}>{props.optionLabel ? props.optionLabel(opt) : opt}</SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}

function renderField(
  setting: SystemSetting,
  category: string,
  value: string,
  onChange: (next: string) => void,
  policy: ModelPolicy,
) {
  const id = `${category}_${setting.key}`
  const label = humanizeKey(setting.key)
  const isBool = setting.value_type === 'boolean' || setting.value_type === 'bool'
  const isNumeric = setting.value_type === 'integer' || setting.value_type === 'float' || setting.value_type === 'int' || setting.value_type === 'number'
  const isFloat = setting.value_type === 'float'

  const labelEl = (
    <Label htmlFor={id} className="flex items-center gap-1.5">
      {label}
      <FieldTooltip description={setting.description} />
    </Label>
  )

  if (setting.key === 'provider') {
    const options = providerOptionsFor(policy, setting)
    return (
      <SelectField
        key={id}
        id={id}
        labelEl={labelEl}
        value={value}
        placeholder="Select provider"
        options={options}
        optionLabel={providerOptionLabel}
        disabled={policy.locked && Boolean(policy.provider)}
        onChange={onChange}
      />
    )
  }

  if (setting.key === 'vector_store_type') {
    return (
      <SelectField
        key={id}
        id={id}
        labelEl={labelEl}
        value={value}
        placeholder="Select vector store"
        options={VECTOR_STORE_OPTIONS}
        onChange={onChange}
      />
    )
  }

  if (setting.key === 'model') {
    const lockedModels = lockedEmbeddingModel(policy)
    if (lockedModels) {
      return (
        <SelectField
          key={id}
          id={id}
          labelEl={labelEl}
          value={value}
          placeholder="Select model"
          options={lockedModels}
          disabled
          onChange={onChange}
        />
      )
    }
  }

  if (isBool) {
    return (
      <div className="space-y-2" key={id}>
        {labelEl}
        <div className="flex items-center gap-2">
          <Switch
            id={id}
            checked={value === 'true'}
            onCheckedChange={(checked) => onChange(checked ? 'true' : 'false')}
          />
          <span className="text-sm text-muted-foreground">{value === 'true' ? 'Enabled' : 'Disabled'}</span>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-2" key={id}>
      {labelEl}
      <Input
        id={id}
        type={isNumeric ? 'number' : 'text'}
        step={isFloat ? '0.1' : undefined}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={setting.default_value || ''}
      />
    </div>
  )
}

function normalizeLockedFormData(
  category: LLMTierCardProps['category'],
  data: Record<string, string>,
  policy: ModelPolicy,
): Record<string, string> {
  if (!policy.locked) return data
  const next = { ...data }
  if (policy.provider && 'provider' in next) {
    next.provider = policy.provider
  }
  if (category === 'embeddings' && policy.embedding_model && 'model' in next) {
    next.model = policy.embedding_model
  }
  return next
}

export default function LLMTierCard({
  category,
  title,
  description,
  icon: Icon,
  settings,
  onSave,
  onReset,
  saving,
  modelPolicy,
}: LLMTierCardProps) {
  const [formData, setFormData] = useState<Record<string, string>>({})
  const [advancedOpen, setAdvancedOpen] = useState(false)
  const policy = useModelPolicy(modelPolicy)
  // PRD-287 US-303: a chat tier's provider and model rows are one closed field.
  const modelPurpose = tierModelPurpose(category)

  useEffect(() => {
    const initial: Record<string, string> = {}
    settings.forEach((s) => {
      initial[s.key] = s.value !== null && s.value !== undefined ? s.value : (s.default_value || '')
    })
    setFormData(normalizeLockedFormData(category, initial, policy))
  }, [settings, category, policy])

  const config = TIER_FIELD_GROUPS[category]

  const { basicSettings, advancedSettings } = useMemo(() => {
    const byKey = new Map(settings.map((s) => [s.key, s]))
    const basic: SystemSetting[] = []
    const advanced: SystemSetting[] = []
    const ordered = config.order
      .map((k) => byKey.get(k))
      .filter((s): s is SystemSetting => Boolean(s))
    // Append any settings not in the explicit order list (forward-compat for new keys)
    const knownKeys = new Set(config.order)
    settings.forEach((s) => {
      if (!knownKeys.has(s.key)) ordered.push(s)
    })
    ordered.forEach((s) => {
      if (modelPurpose && TIER_MODEL_KEYS.has(s.key)) return
      if (config.basic.includes(s.key)) basic.push(s)
      else advanced.push(s)
    })
    return { basicSettings: basic, advancedSettings: advanced }
  }, [settings, config, modelPurpose])

  const handleChange = (key: string, value: string) => {
    setFormData((prev) => ({ ...prev, [key]: value }))
  }

  const handleSave = () => {
    onSave(normalizeLockedFormData(category, formData, policy))
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Icon className="h-5 w-5" />
          {title}
        </CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        <ModelPolicyNotice locked={policy.locked} policy={policy} />

        {modelPurpose && (
          <TierModelField
            purpose={modelPurpose}
            model={formData.model ?? ''}
            provider={formData.provider ?? ''}
            onPick={(model, provider) => setFormData((prev) => ({ ...prev, model, provider }))}
          />
        )}

        {/* Basic fields */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {basicSettings.map((s) =>
            renderField(s, category, formData[s.key] ?? '', (v) => handleChange(s.key, v), policy),
          )}
        </div>

        {/* Advanced (collapsible) */}
        {advancedSettings.length > 0 && (
          <Collapsible open={advancedOpen} onOpenChange={setAdvancedOpen}>
            <CollapsibleTrigger asChild>
              <Button variant="ghost" size="sm" className="gap-2">
                Advanced Settings
                <ChevronDown className={`h-3 w-3 transition-transform ${advancedOpen ? 'rotate-180' : ''}`} />
              </Button>
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-3">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {advancedSettings.map((s) =>
                  renderField(s, category, formData[s.key] ?? '', (v) => handleChange(s.key, v), policy),
                )}
              </div>
            </CollapsibleContent>
          </Collapsible>
        )}

        {/* Actions */}
        <div className="flex justify-end gap-2 pt-2 border-t border-border/30">
          <Button variant="outline" size="sm" onClick={() => onReset()} disabled={saving}>
            <RotateCcw className="h-4 w-4 mr-2" />
            Reset
          </Button>
          <Button size="sm" onClick={handleSave} disabled={saving}>
            {saving ? <Loader2 className="h-4 w-4 animate-spin mr-2" /> : <Save className="h-4 w-4 mr-2" />}
            Save
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
