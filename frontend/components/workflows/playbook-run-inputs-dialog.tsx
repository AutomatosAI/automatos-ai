'use client'

/** The Classic library's Run for a Playbook that declares inputs (PRD-319 US-109): it asks for them first. */

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { PlaybookRunForm, usePlaybookRunForm } from './playbook-run-form'

interface PlaybookRunInputsDialogProps {
  playbook: { name?: string | null; inputs?: unknown }
  running: boolean
  onRun: (inputData: Record<string, unknown>) => void
  onClose: () => void
}

export function PlaybookRunInputsDialog({ playbook, running, onRun, onClose }: PlaybookRunInputsDialogProps) {
  const form = usePlaybookRunForm(playbook.inputs)
  const run = () => {
    const inputData = form.collect()
    if (inputData) onRun(inputData)
  }

  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose() }}>
      <DialogContent size="sm">
        <DialogHeader>
          <DialogTitle>{playbook.name ? `Run ${playbook.name}` : 'Run Playbook'}</DialogTitle>
          <DialogDescription>Fill in what this Playbook needs.</DialogDescription>
        </DialogHeader>
        <PlaybookRunForm form={form} />
        <DialogFooter>
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button onClick={run} disabled={running}>{running ? 'Starting…' : 'Run now'}</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
