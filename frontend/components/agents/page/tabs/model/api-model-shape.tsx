'use client'

/**
 * PRD-291 §4.4, §4.9a — the model of an API agent, in the Model tab's main column: PRD-287's closed model
 * field, which opens its popup (its retired-model warning is the field's own). A pick goes to the page's
 * settings form (`setModelConfig`); the page's Save sends the model_config. The five settings an API model
 * answers with are the side column's (`model-settings.tsx`), on the same form: one draft, one Save.
 * A viewer gets the field locked (no popup).
 */
import { AgentModelField } from '@/components/agents/agent-model-field'
import type { AgentModelConfig } from '../../draft/settings-draft'

export interface ApiModelShapeProps {
  readonly config: AgentModelConfig
  readonly canEdit: boolean
  readonly onChange: (key: string, value: unknown) => void
}

export function ApiModelShape({ config, canEdit, onChange }: ApiModelShapeProps) {
  return (
    <section className="space-y-6" data-testid="model-shape-api">
      <AgentModelField config={config} sessionAgent={false} onFieldChange={onChange} readOnly={!canEdit} />
    </section>
  )
}
