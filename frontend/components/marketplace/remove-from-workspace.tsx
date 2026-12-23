'use client'

/**
 * PRD-315 8.4 and 8.5: the question before a plugin or a skill is removed from the workspace. The server takes it
 * from every agent that uses it (api/workspace_plugins.py, services/workspace_skill_switch.py), and adding it back does
 * not give it to them again, so the question says both. `onRemove` rejects when the server refused, after saying so,
 * which keeps this open to try again.
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'

import { removeNamed } from './words'

interface RemoveFromWorkspaceProps {
  readonly kind: 'plugin' | 'skill'
  /** What is asked about; null while nothing is. */
  readonly name: string | null
  readonly onClose: () => void
  readonly onRemove: () => Promise<void>
}

export function RemoveFromWorkspace({ kind, name, onClose, onRemove }: RemoveFromWorkspaceProps) {
  if (name === null) return null
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`${removeNamed(name)} from this workspace?`}
      description={`Every agent here that uses the ${kind} ${name} loses it. You can add it again from the Marketplace, but you then have to give it back to each agent.`}
      confirmLabel="Remove"
      onConfirm={onRemove}
    />
  )
}
