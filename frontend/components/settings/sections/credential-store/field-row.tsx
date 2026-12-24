'use client'

/**
 * PRD-293 US-407 — the rows of a credential's non-secret fields. `TextRow` is a text box row (name, description,
 * tags); `FieldRow` draws one field of the credential type's schema by its type: text, long text, number, yes/no
 * or a choice. A number box left empty holds no number (undefined, never 0), so a required one is refused.
 * Read-only draws the value as text. A secret field is never drawn here: it is a `SecretField`.
 */
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { SettingRow, type RowIds } from '@/components/settings/parts/setting-row'
import type { CredentialFieldDefinition } from '@/lib/api/credentials'

import { SELECT_CLASS } from './credential-filters'

const CONTROL_WIDTH = 'w-[17rem] max-w-full'

export interface TextRowProps {
  readonly label: string
  readonly help?: string
  readonly value: string
  readonly onChange: (next: string) => void
  readonly readOnly: boolean
  readonly testId: string
}

export function TextRow({ label, help, value, onChange, readOnly, testId }: TextRowProps) {
  return (
    <SettingRow
      label={label} help={help} readOnly={readOnly} value={value} testId={testId}
      control={({ controlId }) => <Input id={controlId} value={value} onChange={(event) => onChange(event.target.value)} className={CONTROL_WIDTH} />}
    />
  )
}

interface Choice {
  readonly name: string
  readonly value: string
}

function choicesOf(field: CredentialFieldDefinition): Choice[] {
  const options = field.typeOptions?.options
  return Array.isArray(options) ? (options as Choice[]) : []
}

function numberTyped(text: string): number | undefined {
  return text === '' ? undefined : Number(text)
}

function readOnlyText(field: CredentialFieldDefinition, value: unknown): string {
  if (field.type === 'boolean') return value ? 'Yes' : 'No'
  if (field.type === 'options') return choicesOf(field).find((choice) => choice.value === value)?.name ?? String(value ?? '')
  return value === undefined || value === null ? '' : String(value)
}

function controlOf(field: CredentialFieldDefinition, value: unknown, onChange: (next: unknown) => void, ids: RowIds) {
  const text = value === undefined || value === null ? '' : String(value)
  const rows = Number(field.typeOptions?.rows ?? 0)
  switch (field.type) {
    case 'boolean':
      return <Checkbox id={ids.controlId} checked={Boolean(value)} onCheckedChange={(checked) => onChange(checked === true)} />
    case 'options':
      return (
        <select id={ids.controlId} value={text} onChange={(event) => onChange(event.target.value)} className={`${SELECT_CLASS} ${CONTROL_WIDTH}`}>
          <option value="" disabled>{`Select ${field.displayName}`}</option>
          {choicesOf(field).map((choice) => <option key={choice.value} value={choice.value}>{choice.name}</option>)}
        </select>
      )
    case 'number':
      return <Input id={ids.controlId} type="number" value={text} placeholder={field.placeholder} onChange={(event) => onChange(numberTyped(event.target.value))} className={CONTROL_WIDTH} />
    default:
      return rows > 1
        ? <Textarea id={ids.controlId} rows={rows} value={text} placeholder={field.placeholder} onChange={(event) => onChange(event.target.value)} className={CONTROL_WIDTH} />
        : <Input id={ids.controlId} value={text} placeholder={field.placeholder} onChange={(event) => onChange(event.target.value)} className={CONTROL_WIDTH} />
  }
}

export interface FieldRowProps {
  readonly field: CredentialFieldDefinition
  readonly value: unknown
  readonly onChange: (next: unknown) => void
  readonly readOnly: boolean
}

export function FieldRow({ field, value, onChange, readOnly }: FieldRowProps) {
  return (
    <SettingRow
      label={field.required ? `${field.displayName} *` : field.displayName} help={field.description}
      readOnly={readOnly} value={readOnlyText(field, value)} testId={`credential-field-${field.name}`}
      control={(ids) => controlOf(field, value, onChange, ids)}
    />
  )
}
