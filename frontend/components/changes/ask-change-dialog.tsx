'use client'

/**
 * PRD-316 §4 step 1 — ask for a change on a ticket. The person picks one of the Executor's templates and gives its
 * values; the Executor writes the change, and somebody reads and signs it before anything is applied.
 */
import { useState } from 'react'
import { Loader2 } from 'lucide-react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useAskForChange } from '@/hooks/use-changes'
import type { ChangeTemplate } from '@/lib/api/changes'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { ChoiceField, LinesField, ParamField, TextField } from './ask-fields'
import { askOf, formFor, missingIn } from './ask-form'
import type { AskExecutor, AskForm } from './ask-form'
import { ASKED, ASK_FOR_A_CHANGE, RISK_WORDS, executorProblem } from './words'

const HOW_IT_WORKS = 'The Executor writes the exact change within your limits. Nothing is applied until someone reads it and signs it.'

interface FormPartProps {
  readonly form: AskForm
  readonly template: ChangeTemplate
  readonly set: (change: Partial<AskForm>) => void
}

function CheckFields({ form, template, set }: FormPartProps) {
  const { pass_if: check, window_seconds: length } = template
  return (
    <div className="grid gap-3 sm:grid-cols-3">
      <ChoiceField label="It worked if the reading is" value={form.op} choices={check.ops} onChange={(op) => set({ op })} />
      <TextField label="Limit" hint={`From ${check.threshold_min} to ${check.threshold_max}.`} value={form.threshold} onChange={(threshold) => set({ threshold })} />
      <TextField label="Check for (seconds)" hint={`From ${length.min} to ${length.max}.`} numeric value={form.windowSeconds} onChange={(windowSeconds) => set({ windowSeconds })} />
    </div>
  )
}

function TemplateFields({ form, template, set }: FormPartProps) {
  return (
    <>
      {template.resources.length > 1 && (
        <ChoiceField label="Where" value={form.resource} choices={template.resources} onChange={(resource) => set({ resource })} />
      )}
      {template.params.map((param) => (
        <ParamField
          key={param.name} param={param} value={form.params[param.name] ?? ''}
          onChange={(value) => set({ params: { ...form.params, [param.name]: value } })}
        />
      ))}
      <LinesField label="Files" hint={`One on each line, within: ${template.path_globs.join(', ')}`} value={form.paths} onChange={(paths) => set({ paths })} />
      <CheckFields form={form} template={template} set={set} />
      <LinesField label="What it could affect" hint="In your own words, for the person who signs." value={form.blastRadius} onChange={(blastRadius) => set({ blastRadius })} />
    </>
  )
}

interface AskChangeDialogProps {
  readonly taskId: number
  /** The connected Executors, each with at least one template. */
  readonly executors: readonly AskExecutor[]
  readonly onClose: () => void
}

function useAskForm(executors: readonly AskExecutor[]) {
  const [form, setForm] = useState<AskForm>(() => formFor(executors[0], executors[0].templates[0]))
  const executor = executors.find((one) => one.id === form.executor) ?? executors[0]
  const template = executor.templates.find((one) => one.name === form.template) ?? executor.templates[0]
  return { form, executor, template, set: (change: Partial<AskForm>) => setForm((now) => ({ ...now, ...change })), start: setForm }
}

export function AskChangeDialog({ taskId, executors, onClose }: AskChangeDialogProps) {
  const { form, executor, template, set, start } = useAskForm(executors)
  const ask = useAskForChange()
  const [problem, setProblem] = useState<string | null>(null)
  const quiet = executorProblem(executor)
  const send = async () => {
    const missing = missingIn(form, template)
    if (missing !== null) { setProblem(`${missing} needs a value.`); return }
    try {
      await ask.mutateAsync(askOf(taskId, form, template))
      toast.success(ASKED)
      onClose()
    } catch (error) {
      setProblem(themeErrorMessage(error))
    }
  }
  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose() }}>
      <DialogContent size="md">
        <DialogHeader>
          <DialogTitle>{ASK_FOR_A_CHANGE}</DialogTitle>
          <DialogDescription>{HOW_IT_WORKS}</DialogDescription>
        </DialogHeader>
        <form className="space-y-3" onSubmit={(event) => { event.preventDefault(); void send() }}>
          {executors.length > 1 && (
            <ChoiceField
              label="Executor" value={executor.id} choices={executors.map((one) => one.id)}
              onChange={(id) => { const next = executors.find((one) => one.id === id); if (next) start(formFor(next, next.templates[0])) }}
            />
          )}
          <ChoiceField
            label="Kind of change" hint={RISK_WORDS[template.risk]} value={template.name} choices={executor.templates.map((one) => one.name)}
            onChange={(name) => { const next = executor.templates.find((one) => one.name === name); if (next) start(formFor(executor, next)) }}
          />
          <TemplateFields form={form} template={template} set={set} />
          {quiet && <p role="status" className="m-0 text-xs text-muted-foreground">{quiet}</p>}
          {problem && <p role="alert" className="m-0 text-sm text-destructive">{problem}</p>}
          <DialogFooter className="gap-2">
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={ask.isLoading}>{ask.isLoading && <Loader2 className="mr-1 h-4 w-4 animate-spin" />}{ASK_FOR_A_CHANGE}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
