'use client'

/**
 * PRD-274 — the "Runtime profile" choice of a saved agent, Full or Lean, on the agent page's Model
 * tab, whatever the runtime and in every edition (the Runtime choice above it is drawn only while
 * session mode is on; this always is).
 *
 * The pick rides the page's settings form as `runtime_profile` (undefined until the person
 * chooses), so the page's Save sends `configuration.runtime_profile` only when they did, through
 * `PUT /api/agents/{id}`, which merges it into the stored configuration.
 *
 * The saved profile, and whether the agent is a system agent, come from the saved agent's read
 * (`use-saved-agent.ts`). The choice stays disabled until that read answers, when it fails, and
 * for a system agent. A viewer (PRD-291 US-108) reads the profile as text.
 */

import { Layers } from 'lucide-react'
import { Label } from '@/components/ui/label'
import {
  PROFILE_READ_FAILED_REASON,
  RUNTIME_PROFILE_HELP,
  RUNTIME_PROFILE_LABEL,
  RUNTIME_PROFILE_OPTIONS,
  SYSTEM_AGENT_PROFILE_REASON,
  savedRuntimeProfile,
  type RuntimeProfile,
  type SavedRuntimeProfile,
} from './runtime-profile-model'
import type { SavedAgentRead } from './use-saved-agent'

const LABEL_ID = 'runtime-profile-label'
const RADIO_NAME = 'runtime-profile'
const NOT_KNOWN = '—'
const READ_ONLY_CLASS = 'rounded-md border border-dashed border-border px-3 py-2 text-sm text-foreground'

/** The shown profile's name, for a viewer. */
function profileName(profile: RuntimeProfile | null): string {
  return RUNTIME_PROFILE_OPTIONS.find((option) => option.id === profile)?.label ?? NOT_KNOWN
}

interface ProfileRadiosProps {
  shown: RuntimeProfile | null
  editable: boolean
  onChoose: (profile: RuntimeProfile) => void
}

function ProfileRadios({ shown, editable, onChoose }: ProfileRadiosProps) {
  return (
    <div className="flex flex-wrap gap-4 text-xs" role="radiogroup" aria-labelledby={LABEL_ID}>
      {RUNTIME_PROFILE_OPTIONS.map(({ id, label }) => (
        <label key={id} className="flex items-center gap-2 text-foreground">
          <input
            type="radio"
            name={RADIO_NAME}
            value={id}
            checked={shown === id}
            disabled={!editable}
            onChange={() => onChoose(id)}
          />
          <span>{label}</span>
        </label>
      ))}
    </div>
  )
}

/** Why the choice cannot change right now; null while loading or when it can. */
function lockedReason(agent: SavedAgentRead, saved: SavedRuntimeProfile | null): string | null {
  if (agent.status === 'failed') return PROFILE_READ_FAILED_REASON
  if (saved?.systemAgent) return SYSTEM_AGENT_PROFILE_REASON
  return null
}

/** The profile to show as chosen: the person's pick over the saved one; none until the read answers. */
function shownProfile(saved: SavedRuntimeProfile | null, draft: RuntimeProfile | undefined): RuntimeProfile | null {
  if (!saved) return null
  if (saved.systemAgent) return saved.profile
  return draft ?? saved.profile
}

interface RuntimeProfileFieldProps {
  /** the saved agent's read, shared with the memory profile choice */
  agent: SavedAgentRead
  /** the person's pick on the form; undefined until they choose */
  value: RuntimeProfile | undefined
  onChange: (profile: RuntimeProfile) => void
  /** a viewer: the profile reads as text and cannot change */
  readOnly?: boolean
}

export function RuntimeProfileField({ agent, value, onChange, readOnly = false }: RuntimeProfileFieldProps) {
  const saved = agent.status === 'ready' ? savedRuntimeProfile(agent.detail) : null
  const editable = saved !== null && !saved.systemAgent && !readOnly
  const shown = shownProfile(saved, value)
  const reason = lockedReason(agent, saved)
  const choose = (profile: RuntimeProfile) => {
    if (editable) onChange(profile)
  }
  return (
    <div className="space-y-3 rounded-lg border border-border/40 p-4" data-testid="runtime-profile">
      <div className="flex items-center gap-2">
        <Layers className="h-4 w-4 text-[hsl(var(--agent))]" aria-hidden />
        <Label id={LABEL_ID} className="text-sm font-medium">{RUNTIME_PROFILE_LABEL}</Label>
      </div>
      {readOnly ? (
        <p className={READ_ONLY_CLASS} data-testid="runtime-profile-read-only">
          {profileName(shown)}
        </p>
      ) : (
        <ProfileRadios shown={shown} editable={editable} onChoose={choose} />
      )}
      {reason && !readOnly && (
        <p className="text-xs text-muted-foreground" data-testid="runtime-profile-locked">
          {reason}
        </p>
      )}
      <p className="text-xs text-muted-foreground">{RUNTIME_PROFILE_HELP}</p>
    </div>
  )
}

export default RuntimeProfileField
