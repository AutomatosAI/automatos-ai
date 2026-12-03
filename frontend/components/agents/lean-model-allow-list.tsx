'use client'

/**
 * PRD-287 D15 (US-408) — a lean agent's allowed models, under its runtime profile on the Model tab of
 * its configuration modal. Drawn only while the profile shown is Lean (picked now, or saved), never for
 * a system agent, and only once the saved agent has been read.
 *
 * The list rides the form as `model_allow_list` (undefined until the person changes it), so the modal's
 * existing save sends `configuration.model_allow_list` only when they did, through `PUT /api/agents/{id}`,
 * which merges it into the stored configuration and checks its shape.
 */
import { AllowedModelsField } from '@/components/models/allowed-models-field'
import type { ModelRoute } from '@/components/models/model-types'
import { MODEL_ALLOW_LIST_EMPTY, MODEL_ALLOW_LIST_HELP, MODEL_ALLOW_LIST_LABEL, savedAllowList } from './lean-model-allow-list-model'
import { RUNTIME_PROFILE_LEAN, savedRuntimeProfile, type RuntimeProfile } from './runtime-profile-model'
import type { SavedAgentRead } from './use-saved-agent'

interface LeanModelAllowListProps {
  /** the saved agent's read, shared with the profile choices */
  agent: SavedAgentRead
  /** the runtime profile the person picked; undefined until they choose */
  profile: RuntimeProfile | undefined
  /** the person's list; undefined until they change it */
  value: ModelRoute[] | undefined
  onChange: (routes: ModelRoute[]) => void
}

export function LeanModelAllowList({ agent, profile, value, onChange }: LeanModelAllowListProps) {
  if (agent.status !== 'ready') return null
  const saved = savedRuntimeProfile(agent.detail)
  if (saved.systemAgent || (profile ?? saved.profile) !== RUNTIME_PROFILE_LEAN) return null
  return (
    <div className="rounded-lg border border-border/40 p-4" data-testid="lean-model-allow-list">
      <AllowedModelsField
        label={MODEL_ALLOW_LIST_LABEL}
        description={MODEL_ALLOW_LIST_HELP}
        emptyText={MODEL_ALLOW_LIST_EMPTY}
        value={value ?? savedAllowList(agent.detail)}
        onChange={onChange}
      />
    </div>
  )
}

export default LeanModelAllowList
