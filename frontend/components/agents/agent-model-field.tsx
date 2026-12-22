'use client'

/**
 * PRD-287 §4.4 (US-303), PRD-291 §4.4 — the model part of the agent page's Model tab: the closed
 * field, writing the `{ model_id, provider }` pair to the page's settings form, which the page's Save
 * sends. A session agent has no field: its model is set where the session runs, so one line stands in
 * its place. A viewer gets the field locked (`ModelField`'s `disabled`): it shows the model and who
 * pays, with no chevron and no popup mounted.
 */
import { Label } from '@/components/ui/label'
import { ModelField } from '@/components/models/model-field'
import type { ModelValue } from '@/components/models/model-types'
import { LLM_DEFAULTS } from '@/lib/llm-defaults'

export const AGENT_MODEL_LABEL = 'AI Model'
export const SESSION_AGENT_MODEL_LINE = 'This agent runs as a session on your machine. Its model is set there.'

/** The two keys of an agent's model_config the field writes. */
export type AgentModelKey = 'model_id' | 'provider'

export interface AgentModelFieldProps {
  /** The agent's model_config as the screen holds it; either part may be missing. */
  config: ModelValue | null | undefined
  /** The agent runs as a CLI session (its runtime is `cli`). */
  sessionAgent: boolean
  /** The screen's own setter for one model_config key. */
  onFieldChange: (key: AgentModelKey, value: string) => void
  /** A viewer: the field shows the model and does not open its popup. */
  readOnly?: boolean
}

/** The stored pair; the install's default while the agent names no model yet. */
export function agentModelValue(config: ModelValue | null | undefined): ModelValue {
  if (config?.model_id) return { model_id: config.model_id, provider: config.provider ?? null }
  return { model_id: LLM_DEFAULTS.model_id, provider: LLM_DEFAULTS.provider }
}

export function AgentModelField({ config, sessionAgent, onFieldChange, readOnly = false }: AgentModelFieldProps) {
  if (sessionAgent) {
    return (
      <p className="text-sm text-muted-foreground" data-testid="agent-model-session">
        {SESSION_AGENT_MODEL_LINE}
      </p>
    )
  }
  const pick = (modelId: string, servingProvider: string) => {
    // The pick is a route: the model and the provider that serves it (PRD-239 S5).
    onFieldChange('model_id', modelId)
    onFieldChange('provider', servingProvider)
  }
  return (
    <div className="space-y-2">
      <Label>{AGENT_MODEL_LABEL}</Label>
      <ModelField label={AGENT_MODEL_LABEL} purpose="agent" value={agentModelValue(config)} onChange={pick} disabled={readOnly} />
    </div>
  )
}
