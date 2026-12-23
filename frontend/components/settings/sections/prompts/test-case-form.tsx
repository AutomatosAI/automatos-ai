'use client'

/**
 * PRD-294 §4.5 (US-201) — add or edit one test case: its name, the values the code fills in (by name), the texts
 * an answer must and must not contain (one per line) and one sentence a judge reads. Saved on its own, not with the
 * section's Save; a refusal (a name in use, an input name the prompt does not take) says the server's sentence.
 *
 * While it holds input not yet saved it is a part of the section's draft (area `cases`): the Save bar names it,
 * the section's Save saves it, Discard closes it, and leaving the page asks first. The card is told, so Edit on
 * another case and Add wait meanwhile.
 */
import { useEffect, useId, useState, type ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/shared/fold/chips'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { addTestCase, editTestCase, type PromptTestCase } from '@/lib/api/system-prompts'

import { bodyOf, fieldsOf, isComplete, sameFields, withNames, type CaseFields } from './case-fields'
import {
  CANCEL, CASES_TITLE, CASE_EXPECTATION, CASE_INPUT, CASE_MUST_CONTAIN, CASE_MUST_NOT_CONTAIN, CASE_NAME, CASE_NOT_SAVED,
  NEEDS_A_CHECK, SAVE_CASE, caseInputLabel,
} from './copy'
import { useRefreshPrompt } from './prompt-queries'

const LABEL_CLASS = 'text-[12.5px] font-medium text-muted-foreground'

/** The area of the section's draft an open case form is in. */
export const CASES_AREA_ID = 'cases'
const CASE_PART_ID = 'prompt-test-case'

function Field({ label, children }: { readonly label: string; readonly children: (id: string) => ReactNode }) {
  const id = useId()
  return (
    <div className="flex flex-col gap-1.5">
      <label htmlFor={id} className={LABEL_CLASS}>{label}</label>
      {children(id)}
    </div>
  )
}

export interface TestCaseFormProps {
  readonly promptId: string
  /** The case being edited; null: a new case. */
  readonly testCase: PromptTestCase | null
  readonly inputNames: readonly string[]
  /** The case must give exactly `inputNames` (a workspace's own prompt): an older case's form is fitted to them. */
  readonly exactNames?: boolean
  readonly onDone: () => void
  /** Told whether the form holds input not yet saved. */
  readonly onChanged?: (changed: boolean) => void
}

export function TestCaseForm({ promptId, testCase, inputNames, exactNames = false, onDone, onChanged }: TestCaseFormProps) {
  const [initial] = useState<CaseFields>(() => {
    const own = fieldsOf(testCase, inputNames)
    return exactNames ? withNames(own, inputNames) : own
  })
  const [fields, setFields] = useState<CaseFields>(initial)
  const save = useInstantSave()
  const refresh = useRefreshPrompt(promptId)
  const changed = !sameFields(fields, initial)
  useEffect(() => { onChanged?.(changed) }, [changed, onChanged])
  const set = (patch: Partial<CaseFields>) => setFields((prev) => ({ ...prev, ...patch }))
  const setInput = (name: string, value: string) => setFields((prev) => ({ ...prev, input: { ...prev.input, [name]: value } }))
  const write = async () => {
    if (!isComplete(fields)) throw new DraftRefusal(NEEDS_A_CHECK)
    if (testCase) await editTestCase(promptId, testCase.id, bodyOf(fields))
    else await addTestCase(promptId, bodyOf(fields))
    await refresh()
  }
  useDraftPart({
    id: CASE_PART_ID, area: CASES_AREA_ID, label: CASES_TITLE, dirty: changed,
    save: async () => { await write(); onDone() },
    discard: onDone,
  })
  const submit = async () => {
    if (await save.run(write, CASE_NOT_SAVED)) onDone()
  }
  const complete = isComplete(fields)
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border bg-secondary/30 p-4" data-testid="test-case-form">
      <Field label={CASE_NAME}>{(id) => <Input id={id} value={fields.name} onChange={(event) => set({ name: event.target.value })} />}</Field>
      {Object.keys(fields.input).length > 0 && <span className={LABEL_CLASS}>{CASE_INPUT}</span>}
      {Object.entries(fields.input).map(([name, value]) => (
        <Field key={name} label={exactNames ? caseInputLabel(name) : name}>
          {(id) => <Textarea id={id} value={value} onChange={(event) => setInput(name, event.target.value)} className="min-h-[72px] font-mono text-[12.5px]" />}
        </Field>
      ))}
      <Field label={CASE_MUST_CONTAIN}>{(id) => <Textarea id={id} value={fields.mustContain} onChange={(event) => set({ mustContain: event.target.value })} />}</Field>
      <Field label={CASE_MUST_NOT_CONTAIN}>{(id) => <Textarea id={id} value={fields.mustNotContain} onChange={(event) => set({ mustNotContain: event.target.value })} />}</Field>
      <Field label={CASE_EXPECTATION}>{(id) => <Input id={id} value={fields.expectation} onChange={(event) => set({ expectation: event.target.value })} />}</Field>
      {!complete && <p className="m-0 text-[12.5px] text-muted-foreground">{NEEDS_A_CHECK}</p>}
      {save.refused && <p role="alert" className="m-0 text-[12.5px] text-destructive" data-testid="test-case-refused">{save.refused}</p>}
      <div className="flex gap-2">
        <Button type="button" className={PART_BUTTON} disabled={!complete || save.phase === 'saving'} onClick={() => { void submit() }}>{SAVE_CASE}</Button>
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onDone}>{CANCEL}</Button>
      </div>
    </div>
  )
}
