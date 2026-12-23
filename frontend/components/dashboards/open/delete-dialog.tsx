'use client'

/**
 * PRD-300 §5.10 (US-212) — deleting a dashboard, a manager's, after the confirmation: "Delete <title>?" and the
 * sentence that its versions and stored figures go with it. The hook takes it out of the cached list; then the
 * outcome is said and `onDeleted` takes the person back to the Dashboards page. A refusal is said by the hook and
 * the dialog stays open.
 */
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useDeleteDashboard } from '@/hooks/use-dashboard-edit'
import { DELETE, DELETED_WITH_IT, dashboardDeleted, deleteTitle } from '@/lib/dashboards/labels'
import type { DashboardRecord } from '@/lib/dashboards/types'

export interface DeleteDialogProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  readonly dashboard: DashboardRecord
  readonly onDeleted: () => void
}

export function DeleteDialog({ open, onOpenChange, dashboard, onDeleted }: DeleteDialogProps) {
  const remove = useDeleteDashboard(dashboard.id)

  const confirm = async () => {
    await remove.mutateAsync()
    toast.success(dashboardDeleted(dashboard.title))
    onDeleted()
  }

  return (
    <DeleteConfirmation
      open={open}
      onOpenChange={onOpenChange}
      title={deleteTitle(dashboard.title)}
      description={DELETED_WITH_IT}
      confirmLabel={DELETE}
      onConfirm={confirm}
    />
  )
}
