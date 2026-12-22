'use client'

/** Asks before a skill leaves the workspace, and says what stays in the marketplace. */
import { useState } from 'react'

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'

import { isOwned, type WorkspaceSkill } from './workspace-skill'

function consequence(skill: WorkspaceSkill): string {
  if (!isOwned(skill)) {
    return `Removes "${skill.name}" from this workspace. The marketplace original stays in the catalogue and can be added again any time. Other workspaces are unaffected.`
  }
  if (skill.forked_from_skill_id) {
    return `Deletes your forked copy of "${skill.name}" from this workspace. The original marketplace skill stays available to add again. This cannot be undone.`
  }
  return `Deletes "${skill.name}" from this workspace permanently. Nothing in the marketplace or other workspaces is affected. This cannot be undone.`
}

export interface RemoveSkillDialogProps {
  /** The skill asked about; none: the dialog is closed. */
  readonly skill: WorkspaceSkill | null
  readonly onClose: () => void
  readonly onRemove: (skill: WorkspaceSkill) => Promise<boolean>
}

export function RemoveSkillDialog({ skill, onClose, onRemove }: RemoveSkillDialogProps) {
  const [removing, setRemoving] = useState(false)
  const confirm = async () => {
    if (!skill) return
    setRemoving(true)
    const removed = await onRemove(skill)
    setRemoving(false)
    if (removed) onClose()
  }
  const owned = skill !== null && isOwned(skill)
  return (
    <AlertDialog open={skill !== null} onOpenChange={(open) => !open && onClose()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{owned ? 'Delete from workspace?' : 'Remove from workspace?'}</AlertDialogTitle>
          <AlertDialogDescription>{skill === null ? '' : consequence(skill)}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={removing}>Cancel</AlertDialogCancel>
          <AlertDialogAction
            onClick={() => void confirm()}
            disabled={removing}
            className="bg-destructive text-destructive-foreground hover:bg-destructive/90"
          >
            {owned ? 'Delete' : 'Remove'}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
