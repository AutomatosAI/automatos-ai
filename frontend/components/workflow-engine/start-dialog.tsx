'use client'

import { useRouter } from 'next/navigation'

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { workflowRunHref } from '@/lib/workflow-links'
import type { Workflow } from '@/types/workflows'
import { StartForm } from './start-form'

/** Start a run from the workflow's own page. */
export function StartDialog({ workflow, onClose }: { workflow: Workflow; onClose: () => void }) {
  const router = useRouter()
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[92vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Start “{workflow.title}”</DialogTitle>
          <DialogDescription>It runs version {workflow.runs_version} to its end, also if a newer version is saved meanwhile.
            {workflow.runs_version !== workflow.latest_version && ` Version ${workflow.latest_version} is not used yet: it waits for a yes.`}</DialogDescription>
        </DialogHeader>
        <StartForm workflow={workflow} onStarted={(run) => router.push(workflowRunHref(run.id) as any)} onCancel={onClose} />
      </DialogContent>
    </Dialog>
  )
}
