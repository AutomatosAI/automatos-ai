'use client'

/**
 * PRD-274, PRD-291 §4.4 — a saved agent's two profile choices, at the foot of its Model tab under either
 * runtime: the runtime profile (Full / Lean) and the memory profile. So a product agent's whole setup is
 * one stop: open the agent, Runtime profile: Lean, Memory profile: a profile, Save. A lean agent also
 * shows the models a product may ask for (PRD-287 US-408, `lean-model-allow-list.tsx`).
 *
 * The saved agent is read once here and shared by all three; each pick rides the page's settings form
 * through `onChange(field, value)`, and the page's Save sends it (`runtimeConfiguration`). A viewer reads
 * all three without changing them.
 */

import { LeanModelAllowList } from './lean-model-allow-list'
import { MemoryProfileField } from './memory-profile-field'
import type { RuntimeFields } from './runtime-section'
import { RuntimeProfileField } from './runtime-profile-field'
import { useSavedAgent } from './use-saved-agent'

interface AgentProfileFieldsProps {
  agentId: number
  value: RuntimeFields
  onChange: <K extends keyof RuntimeFields>(field: K, value: RuntimeFields[K]) => void
  /** false for a viewer */
  canEdit?: boolean
}

export function AgentProfileFields({ agentId, value, onChange, canEdit = true }: AgentProfileFieldsProps) {
  const agent = useSavedAgent(agentId)
  const readOnly = !canEdit
  return (
    <div className="space-y-4" data-testid="agent-profile-fields">
      <RuntimeProfileField
        agent={agent}
        value={value.runtime_profile}
        onChange={(profile) => onChange('runtime_profile', profile)}
        readOnly={readOnly}
      />
      <LeanModelAllowList
        agent={agent}
        profile={value.runtime_profile}
        value={value.model_allow_list}
        onChange={(routes) => onChange('model_allow_list', routes)}
        readOnly={readOnly}
      />
      <MemoryProfileField
        agent={agent}
        value={value.memory_profile}
        onChange={(pick) => onChange('memory_profile', pick)}
        readOnly={readOnly}
      />
    </div>
  )
}

export default AgentProfileFields
