'use client'

import { useState, type FormEvent } from 'react'

import { Button } from '@/components/ui/button'
import { useStartRun } from '@/hooks/use-workflows-api'
import type { Workflow, WorkflowRunRow } from '@/types/workflows'
import { FactForm, isFilled, readAll, typedOf, type Typed } from './fact-form'
import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { failureOf } from './say'

export interface StartFormProps {
  workflow: Workflow
  /** What is known already, by the name of the fact. The person can change it. */
  given?: Record<string, unknown>
  onStarted: (run: WorkflowRunRow) => void
  onCancel?: () => void
}

/** The workflow's facts, each in a field of its own kind, and Start. */
export function StartForm({ workflow, given = {}, onStarted, onCancel }: StartFormProps) {
  const start = useStartRun(workflow.id)
  const wanted = (workflow.runs_head ?? workflow.picture.head).facts
  const [typed, setTyped] = useState<Typed>(() => Object.fromEntries(wanted.map(({ name, kind }) => [name, typedOf(given[name], kind)])))
  const [problem, setProblem] = useState<ErrorNoteText | null>(null)

  const submit = (event: FormEvent) => {
    event.preventDefault()
    try {
      start.mutate(readAll(wanted, typed), { onSuccess: onStarted, onError: (error) => setProblem(failureOf(error)) })
    } catch (error) {
      setProblem(failureOf(error))
    }
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <FactForm wanted={wanted} typed={typed} onChange={setTyped} />
      <ErrorNote error={problem} className="text-sm" />
      <div className="flex flex-wrap justify-end gap-2">
        {onCancel && <Button type="button" variant="outline" onClick={onCancel}>Cancel</Button>}
        <Button type="submit" disabled={start.isLoading || !isFilled(wanted, typed)}>{start.isLoading ? 'Starting…' : 'Start'}</Button>
      </div>
    </form>
  )
}
