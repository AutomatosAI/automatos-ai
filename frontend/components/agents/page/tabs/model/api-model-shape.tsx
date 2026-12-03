'use client'

/**
 * PRD-291 §4.4 — the Model tab of an API agent: PRD-287's closed model field, which opens its popup, then
 * Temperature, Max output tokens and, under Advanced, Top P, Frequency penalty and Presence penalty. Every
 * change goes to the page's settings form (`setModelConfig`); the page's Save sends the model_config.
 * A viewer gets the field locked (no popup) and the settings as text.
 */
import { AgentModelField } from '@/components/agents/agent-model-field'
import type { AgentModelConfig } from '../../draft/settings-draft'
import { ModelSettings } from './model-settings'

export interface ApiModelShapeProps {
  readonly config: AgentModelConfig
  readonly canEdit: boolean
  readonly onChange: (key: string, value: unknown) => void
}

export function ApiModelShape({ config, canEdit, onChange }: ApiModelShapeProps) {
  return (
    <section className="space-y-6" data-testid="model-shape-api">
      <AgentModelField config={config} sessionAgent={false} onFieldChange={onChange} readOnly={!canEdit} />
      <ModelSettings config={config} canEdit={canEdit} onChange={onChange} />
    </section>
  )
}
