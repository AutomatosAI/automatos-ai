'use client'

/**
 * PRD-300 US-232 — the question before a section is removed with everything in it: its title, and how many tiles go
 * with it. Removing it is an unsaved change like any other in the editor, so the change can still be dropped.
 */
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
import { buttonVariants } from '@/components/ui/button'
import { componentOf } from '@/lib/dashboards/document'
import { KEEP_SECTION, REMOVE_SECTION, removeSectionTitle, sectionGoesWith } from '@/lib/dashboards/labels'
import { tilesIn } from '@/lib/dashboards/section-edit'
import type { PageMessage } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'
import { cn } from '@/lib/utils'

import { BAR_BUTTON } from '../open/bar-button'

export interface RemoveSectionDialogProps {
  readonly message: PageMessage
  /** The section asked about, or null when nothing is. */
  readonly id: string | null
  readonly onClose: () => void
  readonly onRemove: (id: string) => void
}

export function RemoveSectionDialog({ message, id, onClose, onRemove }: RemoveSectionDialogProps) {
  const section = id === null ? undefined : componentOf(message, id)
  const title = section !== undefined && isString(section.title) ? section.title : ''
  return (
    <AlertDialog open={section !== undefined} onOpenChange={(open) => (open ? undefined : onClose())}>
      <AlertDialogContent className="max-w-[440px]">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium">{removeSectionTitle(title)}</AlertDialogTitle>
          <AlertDialogDescription className="text-[13px]">
            {section === undefined ? '' : sectionGoesWith(tilesIn(message, section.id))}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <AlertDialogCancel className={cn(buttonVariants({ variant: 'outline', size: 'sm' }), BAR_BUTTON)}>{KEEP_SECTION}</AlertDialogCancel>
          <AlertDialogAction
            className={cn(buttonVariants({ variant: 'destructive', size: 'sm' }), BAR_BUTTON)}
            onClick={() => {
              if (section !== undefined) onRemove(section.id)
              onClose()
            }}
          >
            {REMOVE_SECTION}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
