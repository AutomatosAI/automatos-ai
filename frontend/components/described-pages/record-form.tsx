'use client'

/**
 * PRD-288 §11.4 — `RecordForm`: one input for each field the document names. It makes a record when the
 * address names none, and changes the one it names otherwise, sending only what changed. The server
 * checks the data; its sentence (a 422 names the field) shows beside the form. After saving it opens the
 * page `then` for the saved record, or stays and says it saved. It is disabled, with the reason, while
 * nothing may be written or when the caller's role cannot change the type.
 *
 * A field the person may not write (a `maker` field, or one `written_by` the module) has no input.
 *
 * The inputs are plain state, started from the record when the form is drawn (never set in an effect).
 */
import { useRouter } from 'next/navigation'
import { useId, useState, type FormEvent } from 'react'

import { ErrorState, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useModuleRecord, useSaveModuleRecord } from '@/hooks/use-module-records'
import { pageHref } from '@/lib/described-pages/address'
import { CANNOT_CHANGE_TYPE, LOADING_RECORD, NOT_WRITABLE, SAVE, SAVED, SAVING } from '@/lib/described-pages/labels'
import type { ComponentOf, ModuleRecord, RecordTypeView, RecordsAnswer } from '@/lib/described-pages/types'
import {
  changedData,
  createData,
  fieldsOf,
  initialFormValues,
  isFormField,
  type FormValue,
  type FormValues,
} from '@/lib/described-pages/values'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { FieldInput } from './field-input'
import { PartNote, gateType, useDescribedPage } from './scope'

type FormComponent = ComponentOf<'RecordForm'>

/** Why the form cannot be used, or null when it can. */
export function formBlockedReason(records: RecordsAnswer, type: RecordTypeView): string | null {
  if (!records.writable) return records.reason ?? NOT_WRITABLE
  return type.can_change ? null : CANNOT_CHANGE_TYPE
}

interface FormBodyProps {
  readonly component: FormComponent
  readonly type: RecordTypeView
  readonly records: RecordsAnswer
  readonly record: ModuleRecord | null
}

function FormBody({ component, type, records, record }: FormBodyProps) {
  const { moduleId, pages } = useDescribedPage()
  const router = useRouter()
  const idPrefix = useId()
  const fields = fieldsOf(type, component.fields).filter(isFormField)
  const [initial, setInitial] = useState<FormValues>(() => initialFormValues(fields, record))
  const [values, setValues] = useState<FormValues>(initial)
  const [saved, setSaved] = useState(false)
  const save = useSaveModuleRecord(moduleId)
  const blocked = formBlockedReason(records, type)

  const change = (name: string, value: FormValue) => {
    setValues((current) => ({ ...current, [name]: value }))
    setSaved(false)
  }
  const afterSave = (savedRecord: ModuleRecord) => {
    const next = component.then === undefined ? null : pageHref(pages, component.then, savedRecord.id)
    if (next !== null) {
      router.push(next)
      return
    }
    // a made record leaves an empty form (a second Save must not make a duplicate); a changed one stays
    const kept = record === null ? initialFormValues(fields, null) : values
    setInitial(kept)
    setValues(kept)
    setSaved(true)
  }
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    const data = record === null ? createData(fields, values) : changedData(fields, initial, values)
    save.mutate({ type: component.type, recordId: record?.id ?? null, data }, { onSuccess: afterSave })
  }

  return (
    <form noValidate onSubmit={submit} className="space-y-4">
      {blocked !== null && <PartNote>{blocked}</PartNote>}
      <fieldset disabled={blocked !== null || save.isLoading} className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        {fields.map((field) => (
          <FieldInput
            key={field.name}
            id={`${idPrefix}-${field.name}`}
            field={field}
            value={values[field.name] ?? ''}
            onChange={(value) => change(field.name, value)}
            disabled={blocked !== null}
          />
        ))}
      </fieldset>
      {save.isError && <p role="alert" className="text-sm text-destructive">{themeErrorMessage(save.error)}</p>}
      {saved && <p role="status" className="text-sm text-muted-foreground">{SAVED}</p>}
      <Button type="submit" disabled={blocked !== null || save.isLoading}>
        {save.isLoading ? SAVING : SAVE}
      </Button>
    </form>
  )
}

function ChangeForm({ component, type, records, recordId }: Omit<FormBodyProps, 'record'> & { recordId: string }) {
  const { moduleId } = useDescribedPage()
  const record = useModuleRecord(moduleId, component.type, recordId)
  if (record.isLoading) return <LoadingState variant="inline" label={LOADING_RECORD} />
  if (record.isError || record.data === undefined) {
    return <ErrorState description={themeErrorMessage(record.error)} onRetry={() => void record.refetch()} />
  }
  return <FormBody key={record.data.id} component={component} type={type} records={records} record={record.data} />
}

export function RecordForm({ component }: { component: FormComponent }) {
  const { records, recordId } = useDescribedPage()
  const gate = gateType(records, component.type, false)
  if ('note' in gate) return <PartNote>{gate.note}</PartNote>
  if (recordId === null) return <FormBody component={component} type={gate.type} records={gate.records} record={null} />
  return <ChangeForm component={component} type={gate.type} records={gate.records} recordId={recordId} />
}
