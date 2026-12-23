'use client'

/**
 * PRD-300 §5.13 (US-215) — the question before a change made in the editor is dropped: Cancel, or Discard on the
 * band, when something was changed. Nothing was stored, so dropping it only closes the editor.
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
import { DROP_CHANGE, DROP_CHANGE_LINE, DROP_CHANGE_TITLE, KEEP_CHANGING } from '@/lib/dashboards/labels'
import { cn } from '@/lib/utils'

import { BAR_BUTTON } from '../open/bar-button'

export interface DropChangeDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly onDrop: () => void
}

export function DropChangeDialog({ open, onOpenChange, onDrop }: DropChangeDialogProps) {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent className="max-w-[440px]">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium">{DROP_CHANGE_TITLE}</AlertDialogTitle>
          <AlertDialogDescription className="text-[13px]">{DROP_CHANGE_LINE}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <AlertDialogCancel className={cn(buttonVariants({ variant: 'outline', size: 'sm' }), BAR_BUTTON)}>{KEEP_CHANGING}</AlertDialogCancel>
          <AlertDialogAction className={cn(buttonVariants({ variant: 'destructive', size: 'sm' }), BAR_BUTTON)} onClick={onDrop}>
            {DROP_CHANGE}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
