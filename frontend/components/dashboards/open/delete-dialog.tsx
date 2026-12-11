'use client'

/**
 * PRD-300 §5.10 (US-212) — deleting a dashboard, a manager's, after the confirmation: "Delete <title>?" and the
 * sentence that its versions and stored figures go with it. The hook takes it out of the cached list; then the
 * outcome is said and `onDeleted` takes the person back to the Dashboards page. A refusal is said by the hook and
 * the dialog stays open.
 */
import type { MouseEvent } from 'react'
import { Trash2 } from 'lucide-react'
import { toast } from 'sonner'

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
import { useDeleteDashboard } from '@/hooks/use-dashboard-edit'
import { CANCEL, DELETE, DELETED_WITH_IT, dashboardDeleted, deleteTitle } from '@/lib/dashboards/labels'
import type { DashboardRecord } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { BAR_BUTTON, BAR_ICON } from './bar-button'

export interface DeleteDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly dashboard: DashboardRecord
  readonly onDeleted: () => void
}

export function DeleteDialog({ open, onOpenChange, dashboard, onDeleted }: DeleteDialogProps) {
  const remove = useDeleteDashboard(dashboard.id)

  const confirm = (event: MouseEvent<HTMLButtonElement>) => {
    // The dialog stays open until the server has answered.
    event.preventDefault()
    remove.mutate(undefined, {
      onSuccess: () => {
        toast.success(dashboardDeleted(dashboard.title))
        onOpenChange(false)
        onDeleted()
      },
    })
  }

  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent className="max-w-[440px]">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium">{deleteTitle(dashboard.title)}</AlertDialogTitle>
          <AlertDialogDescription className="text-[13px]">{DELETED_WITH_IT}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <AlertDialogCancel className={cn(buttonVariants({ variant: 'outline', size: 'sm' }), BAR_BUTTON)}>{CANCEL}</AlertDialogCancel>
          <AlertDialogAction
            className={cn(buttonVariants({ variant: 'destructive', size: 'sm' }), BAR_BUTTON)}
            disabled={remove.isLoading}
            onClick={confirm}
          >
            <Trash2 aria-hidden className={BAR_ICON} />
            {DELETE}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
