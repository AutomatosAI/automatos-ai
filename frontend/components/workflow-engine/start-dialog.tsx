'use client'

import { useRouter } from 'next/navigation'

import { AlertTriangle } from 'lucide-react'

import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { workflowRunHref } from '@/lib/workflow-links'
import type { Workflow } from '@/types/workflows'
import { StartForm } from './start-form'

/** Start a run from the workflow's own page. */
export function StartDialog({ workflow, onClose }: { workflow: Workflow; onClose: () => void }) {
  const router = useRouter()
  const warnings = workflow.runs_approval_warnings ?? workflow.approval_warnings ?? []
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="max-h-[92vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Start “{workflow.title}”</DialogTitle>
          <DialogDescription>It runs version {workflow.runs_version} to its end, also if a newer version is saved meanwhile.
            {workflow.runs_version !== workflow.latest_version && ` Version ${workflow.latest_version} is not used yet: it waits for a yes.`}</DialogDescription>
        </DialogHeader>
        {warnings.length > 0 && (
          <div role="alert" className="space-y-1 rounded-lg border border-warning bg-warning/10 p-3 text-xs text-foreground">
            <p className="flex items-center gap-1.5 font-medium"><AlertTriangle className="h-3.5 w-3.5 text-warning" aria-hidden="true" />Solo workspace warning</p>
            <ul className="list-disc space-y-0.5 pl-5">{warnings.map((one) => <li key={one}>{one}</li>)}</ul>
          </div>
        )}
        <StartForm workflow={workflow} onStarted={(run) => router.push(workflowRunHref(run.id) as any)} onCancel={onClose} />
      </DialogContent>
    </Dialog>
  )
}
