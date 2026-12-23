'use client'

/**
 * PRD-300 US-232 — the question before a section is removed with everything in it: its title, and how many tiles go
 * with it. Removing it is an unsaved change like any other in the editor, so the change can still be dropped.
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { componentOf } from '@/lib/dashboards/document'
import { KEEP_SECTION, REMOVE_SECTION, removeSectionTitle, sectionGoesWith } from '@/lib/dashboards/labels'
import { tilesIn } from '@/lib/dashboards/section-edit'
import type { PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

export interface RemoveSectionDialogProps {
  readonly message: PageMessage
  /** The section asked about, or null when nothing is. */
  readonly id: string | null
  readonly onClose: () => void
  readonly onRemove: (id: string) => void
}

export function RemoveSectionDialog({ message, id, onClose, onRemove }: RemoveSectionDialogProps) {
  const section = id === null ? undefined : componentOf(message, id)
  if (section === undefined) return null
  return (
    <DeleteConfirmation
      open
      onOpenChange={(open) => (open ? undefined : onClose())}
      title={removeSectionTitle(isString(section.title) ? section.title : '')}
      description={sectionGoesWith(tilesIn(message, section.id))}
      confirmLabel={REMOVE_SECTION}
      cancelLabel={KEEP_SECTION}
      onConfirm={() => onRemove(section.id)}
    />
  )
}
