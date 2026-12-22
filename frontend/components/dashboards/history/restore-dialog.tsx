'use client'

/**
 * PRD-300 §5.13 (US-217, D20) — going back to a version shown before, after its confirmation: "Show the version of
 * 8 Dec again?", that it is saved as a new version and, where approval is on, that it waits like any other change.
 * Then the same two outcomes as any save (shown at once, or waiting). A refusal is said by the hook, and the dialog
 * stays open.
 */
import type { MouseEvent } from 'react'
import { RotateCcw } from 'lucide-react'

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
import { useRestoreDashboardVersion } from '@/hooks/use-dashboard-edit'
import { dayWords } from '@/lib/dashboards/format'
import { CANCEL, RESTORE_WAITS, SAVED_AS_NEW_VERSION, SHOW_VERSION_AGAIN, showVersionAgainTitle } from '@/lib/dashboards/labels'
import type { VersionRow } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

import { versionSentence } from '../draft/outcomes'
import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'

export interface RestoreDialogProps {
  readonly dashboardId: string
  /** The version to show again; none closes the dialog. */
  readonly version: VersionRow | null
  readonly needsApproval: boolean
  /** The version shown when this one was chosen: going back is refused when someone saved since. */
  readonly baseVersion: string | null
  readonly onClose: () => void
  /** Saved as a new version: `sentence` is the outcome to say. */
  readonly onRestored: (sentence: string) => void
}

export function RestoreDialog({ dashboardId, version, needsApproval, baseVersion, onClose, onRestored }: RestoreDialogProps) {
  const restore = useRestoreDashboardVersion(dashboardId)
  const confirm = (event: MouseEvent<HTMLButtonElement>) => {
    // The dialog stays open until the server has answered.
    event.preventDefault()
    if (version === null) return
    restore.mutate({ versionId: version.version, baseVersion }, { onSuccess: (change) => onRestored(versionSentence(change)) })
  }
  const when = version === null ? '' : dayWords(version.created_at, new Date())
  return (
    <AlertDialog open={version !== null} onOpenChange={(open) => !open && onClose()}>
      <AlertDialogContent className="max-w-[440px]">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium">{showVersionAgainTitle(when)}</AlertDialogTitle>
          <AlertDialogDescription className="text-[13px]">
            {needsApproval ? `${SAVED_AS_NEW_VERSION} ${RESTORE_WAITS}` : SAVED_AS_NEW_VERSION}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <AlertDialogCancel className={cn(buttonVariants({ variant: 'outline', size: 'sm' }), BAR_BUTTON)}>{CANCEL}</AlertDialogCancel>
          <AlertDialogAction className={cn(buttonVariants({ size: 'sm' }), BAR_BUTTON)} disabled={restore.isLoading} onClick={confirm}>
            <RotateCcw aria-hidden className={BAR_ICON} />
            {SHOW_VERSION_AGAIN}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
