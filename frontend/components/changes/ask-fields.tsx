'use client'

/** PRD-316 — the fields of the ask form: a label, the control, and its limits under it. */
import { useId } from 'react'
import type { ReactNode } from 'react'

import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import type { TemplateParam } from '@/lib/api/changes'

import { limitWords } from './words'

interface FieldProps {
  readonly label: string
  readonly hint?: string
  readonly value: string
  readonly onChange: (value: string) => void
}

const SELECT = 'h-10 w-full rounded-md border border-border bg-background px-3 text-sm text-foreground'

function Frame({ id, label, hint, children }: Pick<FieldProps, 'label' | 'hint'> & { readonly id: string; readonly children: ReactNode }) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      {children}
      {hint && <p id={`${id}-hint`} className="m-0 text-xs text-muted-foreground">{hint}</p>}
    </div>
  )
}

export function TextField({ label, hint, value, onChange, numeric = false }: FieldProps & { readonly numeric?: boolean }) {
  const id = useId()
  return (
    <Frame id={id} label={label} hint={hint}>
      <Input
        id={id} value={value} inputMode={numeric ? 'numeric' : undefined} autoComplete="off"
        aria-describedby={hint ? `${id}-hint` : undefined} onChange={(event) => onChange(event.target.value)}
      />
    </Frame>
  )
}

export function LinesField({ label, hint, value, onChange }: FieldProps) {
  const id = useId()
  return (
    <Frame id={id} label={label} hint={hint}>
      <Textarea id={id} rows={2} value={value} aria-describedby={hint ? `${id}-hint` : undefined} onChange={(event) => onChange(event.target.value)} />
    </Frame>
  )
}

export function ChoiceField({ label, hint, value, onChange, choices }: FieldProps & { readonly choices: readonly string[] }) {
  const id = useId()
  return (
    <Frame id={id} label={label} hint={hint}>
      <select id={id} value={value} className={SELECT} aria-describedby={hint ? `${id}-hint` : undefined} onChange={(event) => onChange(event.target.value)}>
        {choices.map((choice) => <option key={choice} value={choice}>{choice}</option>)}
      </select>
    </Frame>
  )
}

/** One of the template's values, as a list when the Executor allows only some. */
export function ParamField({ param, value, onChange }: Pick<FieldProps, 'value' | 'onChange'> & { readonly param: TemplateParam }) {
  const shared = { label: param.name, hint: limitWords(param), value, onChange }
  return param.type === 'enum' ? <ChoiceField {...shared} choices={param.values ?? []} /> : <TextField {...shared} numeric={param.type === 'int'} />
}
