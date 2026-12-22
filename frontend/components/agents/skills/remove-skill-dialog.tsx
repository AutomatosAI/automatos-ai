'use client'

/** Asks before a skill leaves the workspace, by its name, and says what stays in the Marketplace. */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'

import { isOwned, type WorkspaceSkill } from './workspace-skill'

function consequence(skill: WorkspaceSkill): string {
  if (!isOwned(skill)) {
    return 'It stays in the Marketplace, and you can add it again any time. Other workspaces keep it.'
  }
  if (skill.forked_from_skill_id) {
    return 'Your own copy of a Marketplace skill is deleted, and this cannot be undone. The original stays in the Marketplace, and you can add it again.'
  }
  return 'It is deleted, and this cannot be undone. Nothing in the Marketplace or in other workspaces changes.'
}

export interface RemoveSkillDialogProps {
  /** The skill asked about; none: the dialog is closed. */
  readonly skill: WorkspaceSkill | null
  readonly onClose: () => void
  /** False when it was refused, after saying so: the question then stays open to try again. */
  readonly onRemove: (skill: WorkspaceSkill) => Promise<boolean>
}

export function RemoveSkillDialog({ skill, onClose, onRemove }: RemoveSkillDialogProps) {
  if (skill === null) return null
  const word = isOwned(skill) ? 'Delete' : 'Remove'
  return (
    <DeleteConfirmation
      open
      onOpenChange={(next) => !next && onClose()}
      title={`${word} the skill ${skill.name} from this workspace?`}
      description={consequence(skill)}
      confirmLabel={word}
      onConfirm={async () => {
        if (!(await onRemove(skill))) throw new Error('The skill was not removed.')
      }}
    />
  )
}
