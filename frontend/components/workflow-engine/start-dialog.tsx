'use client'

import { useState, type FormEvent } from 'react'
import { useRouter } from 'next/navigation'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useStartRun } from '@/hooks/use-workflows-api'
import { workflowRunHref } from '@/lib/workflow-links'
import type { Workflow } from '@/types/workflows'
import { FactForm, isFilled, readAll, type Typed } from './fact-form'
import { failureOf } from './say'

/** Start a run: the workflow's facts, each in a field of its own kind. */
export function StartDialog({ workflow, onClose }: { workflow: Workflow; onClose: () => void }) {
  const router = useRouter()
  const start = useStartRun(workflow.id)
  const [typed, setTyped] = useState<Typed>({})
  const [problem, setProblem] = useState<string | null>(null)
  const wanted = workflow.picture.head.facts

  const submit = (event: FormEvent) => {
    event.preventDefault()
    try {
      start.mutate(readAll(wanted, typed), {
        onSuccess: (run) => router.push(workflowRunHref(run.id) as any),
        onError: (error) => setProblem(failureOf(error)),
      })
    } catch (error) {
      setProblem(failureOf(error))
    }
  }

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent>
        <form onSubmit={submit} className="space-y-4">
          <DialogHeader>
            <DialogTitle>Start “{workflow.title}”</DialogTitle>
            <DialogDescription>
              It runs version {workflow.latest_version} to its end, also if a newer version is saved meanwhile.
            </DialogDescription>
          </DialogHeader>
          <FactForm wanted={wanted} typed={typed} onChange={setTyped} />
          {problem && <p role="alert" className="text-sm text-destructive">{problem}</p>}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={start.isLoading || !isFilled(wanted, typed)}>{start.isLoading ? 'Starting…' : 'Start'}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
