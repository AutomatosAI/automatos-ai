'use client'

/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the question before a tile from the chat, a new dashboard or a draft
 * opened from the chat replaces a draft that is waiting (Data's store holds one). Keep the draft changes nothing;
 * Replace it goes on and drops the waiting draft. `line` says what would replace it: a tile being added unless given.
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
import { KEEP_THE_DRAFT, REPLACE_HELD_LINE, REPLACE_HELD_TITLE, REPLACE_IT } from '@/lib/dashboards/labels-chat-card'
import { cn } from '@/lib/utils'

import { BAR_BUTTON } from '../open/bar-button'

export interface ReplaceHeldDialogProps {
  readonly open: boolean
  readonly line?: string
  readonly onKeep: () => void
  readonly onReplace: () => void
}

export function ReplaceHeldDialog({ open, line = REPLACE_HELD_LINE, onKeep, onReplace }: ReplaceHeldDialogProps) {
  return (
    <AlertDialog open={open} onOpenChange={(next) => (next ? undefined : onKeep())}>
      <AlertDialogContent className="max-w-[440px]">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium">{REPLACE_HELD_TITLE}</AlertDialogTitle>
          <AlertDialogDescription className="text-[13px]">{line}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <AlertDialogCancel className={cn(buttonVariants({ variant: 'outline', size: 'sm' }), BAR_BUTTON)}>{KEEP_THE_DRAFT}</AlertDialogCancel>
          <AlertDialogAction className={cn(buttonVariants({ size: 'sm' }), BAR_BUTTON)} onClick={onReplace}>
            {REPLACE_IT}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
