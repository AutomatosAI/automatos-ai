'use client'

import { useState } from 'react'

import { useCanAct } from '@/components/command-center/use-can-act'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useControlRun } from '@/hooks/use-workflows-api'
import type { WorkflowRun } from '@/types/workflows'
import { ErrorNote } from '@/components/shared'
import { failureOf } from './say'

/** Pause, resume, or stop. A stop says first what it does not undo. */
export function RunControls({ run }: { run: WorkflowRun }) {
  const canAct = useCanAct()
  const control = useControlRun(run.id)
  const [stopping, setStopping] = useState(false)
  if (!canAct || run.ended_at) return null
  const paused = run.state === 'paused'
  return (
    <div className="flex flex-col items-end gap-2">
      <div className="flex gap-2">
        <Button variant="outline" disabled={control.isLoading} onClick={() => control.mutate(paused ? 'resume' : 'pause')}>{paused ? 'Resume' : 'Pause'}</Button>
        <Button variant="outline" disabled={control.isLoading} onClick={() => setStopping(true)}>Stop</Button>
      </div>
      <ErrorNote error={failureOf(control.error)} className="text-sm" />
      <Dialog open={stopping} onOpenChange={setStopping}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Stop this run?</DialogTitle>
            <DialogDescription>It ends here, and cannot be started again from where it was.</DialogDescription>
          </DialogHeader>
          {run.changed.length > 0 ? (
            <div className="text-sm">
              <p className="font-medium">This has already happened, or is happening now, and stays as it is:</p>
              <ul className="mt-1 list-disc pl-5">{run.changed.map((one) => <li key={one} className="break-words">{one}</li>)}</ul>
            </div>
          ) : <p className="text-sm">It has changed nothing outside this workspace.</p>}
          <DialogFooter>
            <Button variant="outline" onClick={() => setStopping(false)}>Let it run</Button>
            <Button variant="destructive" onClick={() => { setStopping(false); control.mutate('stop') }}>Stop it</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
