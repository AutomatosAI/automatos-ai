'use client'

/**
 * PRD-288 Wave 3 (§11.6) — "Back to the default": asks first (an alert dialog: Cancel, then the
 * confirm), then removes the workspace's version and any version that waits.
 */
import { Button } from '@/components/ui/button'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog'
import { useBackToDefault } from '@/hooks/use-module-page-edit'
import { BACK_CONFIRM, BACK_DESCRIPTION, BACK_TITLE, BACK_TO_DEFAULT, CANCEL } from '@/lib/described-pages/edit/labels'

interface BackToDefaultProps {
  readonly moduleId: string
  readonly pageId: string
}

export function BackToDefault({ moduleId, pageId }: BackToDefaultProps) {
  const back = useBackToDefault(moduleId, pageId)
  return (
    <AlertDialog>
      <AlertDialogTrigger asChild>
        <Button size="sm" variant="outline" disabled={back.isLoading}>{BACK_TO_DEFAULT}</Button>
      </AlertDialogTrigger>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{BACK_TITLE}</AlertDialogTitle>
          <AlertDialogDescription>{BACK_DESCRIPTION}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{CANCEL}</AlertDialogCancel>
          <AlertDialogAction onClick={() => back.mutate()}>{BACK_CONFIRM}</AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}
