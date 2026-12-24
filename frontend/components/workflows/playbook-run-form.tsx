'use client'

/**
 * The form a Playbook's Run draws from its declared inputs (PRD-319 US-109), used by the Studio Run dialog and
 * the Classic library's.
 */

import { useMemo, useState } from 'react'
import { Label } from '@/components/ui/label'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group'
import { Textarea } from '@/components/ui/textarea'
import {
  declaredRunInputs,
  missingRunInputs,
  runInputData,
  type RunInput,
  type RunInputValues,
} from './playbook-run-inputs'

export function usePlaybookRunForm(inputs: unknown) {
  const fields = useMemo(() => declaredRunInputs(inputs), [inputs])
  const [values, setValues] = useState<RunInputValues>({})
  const [tried, setTried] = useState(false)
  const missing = missingRunInputs(fields, values)

  return {
    fields,
    values,
    /** The empty required inputs, named once a run was asked for. */
    missing: tried ? missing : [],
    change: (name: string, value: string | boolean) => setValues((old) => ({ ...old, [name]: value })),
    /** The run's `input_data`, or null while a required input is empty. */
    collect: (): Record<string, unknown> | null => {
      setTried(true)
      return missing.length ? null : runInputData(fields, values)
    },
  }
}

export type PlaybookRunFormState = ReturnType<typeof usePlaybookRunForm>

interface YesNoProps {
  id: string
  field: RunInput
  value: string | boolean | null
  onChange: (value: boolean) => void
}

/** A switch starts at the declared default. With none, neither answer is chosen until a person picks one. */
function YesNo({ id, field, value, onChange }: YesNoProps) {
  if (field.initial !== null) {
    return (
      <div className="flex items-center gap-2 text-sm">
        <Switch id={id} checked={value === true} onCheckedChange={onChange} />
        <span>{value === true ? 'Yes' : 'No'}</span>
      </div>
    )
  }
  const chosen = value === null ? '' : value === true ? 'yes' : 'no'
  return (
    <RadioGroup id={id} aria-label={field.name} aria-required={field.required} value={chosen}
      onValueChange={(next) => onChange(next === 'yes')} className="flex gap-4">
      {[['yes', 'Yes'], ['no', 'No']].map(([key, label]) => (
        <div key={key} className="flex items-center gap-2 text-sm">
          <RadioGroupItem id={`${id}-${key}`} value={key} />
          <Label htmlFor={`${id}-${key}`}>{label}</Label>
        </div>
      ))}
    </RadioGroup>
  )
}

function RunField({ field, form }: { field: RunInput; form: PlaybookRunFormState }) {
  const id = `playbook-run-input-${field.name}`
  const value = form.values[field.name] ?? field.initial
  const isMissing = form.missing.includes(field.name)
  const common = { id, 'aria-invalid': isMissing, 'aria-required': field.required }

  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{field.required ? `${field.name} (required)` : field.name}</Label>
      {field.description && <p className="text-xs text-muted-foreground">{field.description}</p>}
      {field.kind === 'boolean' ? (
        <YesNo id={id} field={field} value={value} onChange={(on) => form.change(field.name, on)} />
      ) : field.kind === 'number' ? (
        <Input {...common} type="number" value={String(value)}
          onChange={(e) => form.change(field.name, e.target.value)} />
      ) : (
        <Textarea {...common} rows={2} value={String(value)}
          onChange={(e) => form.change(field.name, e.target.value)} />
      )}
      {isMissing && <p role="alert" className="text-xs text-destructive">{field.name} is required.</p>}
    </div>
  )
}

/** Nothing for a Playbook that declares no inputs. */
export function PlaybookRunForm({ form }: { form: PlaybookRunFormState }) {
  if (form.fields.length === 0) return null
  return (
    <div className="space-y-3">
      <div className="max-h-[45vh] space-y-3 overflow-y-auto p-1">
        {form.fields.map((field) => <RunField key={field.name} field={field} form={form} />)}
      </div>
      <p className="text-xs text-muted-foreground">
        A timer uses the defaults. When a required input has none, the timer&apos;s run stops and asks you.
      </p>
    </div>
  )
}
