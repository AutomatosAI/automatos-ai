'use client'

/**
 * PRD-288 §11.1 and §11.4 — one input of a `RecordForm`, by its field's type, each with a real
 * `<label htmlFor>` carrying the field's label:
 *
 * text → input · long_text → textarea · number → a number input · boolean → a switch · date → a date
 * input · datetime → a local date-and-time input (sent as ISO 8601 with the browser's offset, ./values) ·
 * choice → a native select of its choices (a first empty option when it may be left empty) · record → a
 * native select of the referenced type's first 100 records, by their title.
 */
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import { useModuleRecordList } from '@/hooks/use-module-records'
import { CHOOSE_RECORD, NO_CHOICE } from '@/lib/described-pages/labels'
import { RECORD_CHOICES_LIMIT } from '@/lib/described-pages/list-query'
import type { FieldType, RecordField, RecordsQuery } from '@/lib/described-pages/types'
import { recordTitle, typeOf, type FormValue } from '@/lib/described-pages/values'

import { NativeSelect, type SelectOption } from './native-select'
import { useDescribedPage } from './scope'

const INPUT_TYPES: Readonly<Partial<Record<FieldType, string>>> = {
  text: 'text',
  number: 'number',
  date: 'date',
  datetime: 'datetime-local',
}
const RECORD_CHOICES_QUERY: RecordsQuery = { limit: RECORD_CHOICES_LIMIT }

export interface FieldInputProps {
  readonly id: string
  readonly field: RecordField
  readonly value: FormValue
  readonly onChange: (value: FormValue) => void
  readonly disabled: boolean
}

function asText(value: FormValue): string {
  return typeof value === 'string' ? value : ''
}

/** A choice's options: its choices as they are, after an empty one when it may be left empty. */
export function choiceOptions(field: RecordField): readonly SelectOption[] {
  const choices = field.choices.map((choice) => ({ value: choice, text: choice }))
  return field.required ? choices : [{ value: '', text: NO_CHOICE }, ...choices]
}

function SwitchField({ id, field, value, onChange, disabled }: FieldInputProps) {
  return (
    <div className="flex items-center gap-3">
      <Switch id={id} checked={value === true} onCheckedChange={onChange} disabled={disabled} />
      <Label htmlFor={id}>{field.label}</Label>
    </div>
  )
}

function TextField({ id, field, value, onChange, disabled }: FieldInputProps) {
  const text = asText(value)
  return (
    <div className="space-y-1">
      <Label htmlFor={id}>{field.label}</Label>
      {field.type === 'long_text' ? (
        <Textarea id={id} value={text} disabled={disabled} onChange={(event) => onChange(event.target.value)} />
      ) : (
        <Input id={id} type={INPUT_TYPES[field.type] ?? 'text'} value={text} disabled={disabled} onChange={(event) => onChange(event.target.value)} />
      )}
    </div>
  )
}

/** A `record` field: the referenced type's first records by title, and the current one if it is further on. */
function RecordChoice({ id, field, value, onChange, disabled, of }: FieldInputProps & { of: string }) {
  const { moduleId, records } = useDescribedPage()
  const type = records === null ? undefined : typeOf(records, of)
  const list = useModuleRecordList(moduleId, of, RECORD_CHOICES_QUERY, type !== undefined && type.can_read)
  const current = asText(value)
  const known = (list.data?.records ?? []).map((record) => ({
    value: record.id,
    text: type === undefined ? record.id : recordTitle(type, record),
  }))
  const missing = current !== '' && !known.some((option) => option.value === current) ? [{ value: current, text: current }] : []
  const options = [{ value: '', text: CHOOSE_RECORD }, ...missing, ...known]
  return <NativeSelect id={id} label={field.label} value={current} options={options} onChange={onChange} disabled={disabled} />
}

export function FieldInput(props: FieldInputProps) {
  const { field } = props
  if (field.type === 'boolean') return <SwitchField {...props} />
  if (field.type === 'choice') {
    return (
      <NativeSelect
        id={props.id}
        label={field.label}
        value={asText(props.value)}
        options={choiceOptions(field)}
        onChange={props.onChange}
        disabled={props.disabled}
      />
    )
  }
  if (field.type === 'record' && field.of !== null) return <RecordChoice {...props} of={field.of} />
  return <TextField {...props} />
}
