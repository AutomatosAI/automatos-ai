'use client'

/**
 * PRD-287 US-204 and US-307 — name a deployment, or change one: its name as Azure shows it (fixed once
 * named), which model it runs (typed, or chosen from the model popup in single mode), a shown name, and a
 * size used only when the model has no published one.
 */
import { useEffect, useId, useState } from 'react'
import type { FormEvent } from 'react'
import { Loader2 } from 'lucide-react'

import { ModelPopup } from '@/components/models/model-popup'
import type { CatalogModel } from '@/components/models/model-types'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  CANCEL, CHOOSE_FROM_LIST, FIELD_MODEL, FIELD_MODEL_HINT, FIELD_NAME, FIELD_NAME_HINT, FIELD_SHOWN_NAME, FIELD_SIZE,
  FIELD_SIZE_HINT, SAVE_DEPLOYMENT,
} from './deployment-copy'
import type { DeploymentFormTarget, DeploymentFormValues } from './deployment-types'

export interface DeploymentFormProps {
  target: DeploymentFormTarget
  busy: boolean
  onSave: (values: DeploymentFormValues) => void
  onCancel: () => void
  /** Told whether a field holds something typed and not saved; false once the form closes. Pass a stable function. */
  onTyped?: (typed: boolean) => void
}

interface FieldProps {
  id: string
  label: string
  hint?: string
  value: string
  onChange: (value: string) => void
  disabled?: boolean
  inputMode?: 'numeric'
}

function Field({ id, label, hint, value, onChange, disabled = false, inputMode }: FieldProps) {
  return (
    <div className="space-y-1.5">
      <Label htmlFor={id}>{label}</Label>
      <Input id={id} value={value} onChange={(event) => onChange(event.target.value)} disabled={disabled} inputMode={inputMode} />
      {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
    </div>
  )
}

function differs(values: DeploymentFormValues, started: DeploymentFormValues): boolean {
  return (Object.keys(values) as (keyof DeploymentFormValues)[]).some((field) => values[field] !== started[field])
}

export function DeploymentForm({ target, busy, onSave, onCancel, onTyped }: DeploymentFormProps) {
  const ids = useId()
  const [values, setValues] = useState<DeploymentFormValues>(target.values)
  const [choosing, setChoosing] = useState(false)
  const typed = differs(values, target.values)
  useEffect(() => {
    onTyped?.(typed)
    return () => onTyped?.(false)
  }, [typed, onTyped])
  const set = (field: keyof DeploymentFormValues) => (value: string) => setValues((now) => ({ ...now, [field]: value }))
  const pick = (model: CatalogModel) => setValues((now) => ({ ...now, base_model: model.model_id }))
  const submit = (event: FormEvent) => {
    event.preventDefault()
    event.stopPropagation()
    onSave(values)
  }
  return (
    <form onSubmit={submit} className="space-y-3 rounded-2xl border border-border/30 bg-secondary/20 p-3" data-testid="deployment-form">
      <Field id={`${ids}-name`} label={FIELD_NAME} hint={FIELD_NAME_HINT} value={values.model_id} onChange={set('model_id')} disabled={target.mode === 'edit'} />
      <div className="space-y-1.5">
        <Field id={`${ids}-model`} label={FIELD_MODEL} hint={FIELD_MODEL_HINT} value={values.base_model} onChange={set('base_model')} />
        <Button type="button" variant="ghost" size="sm" className="rounded-full text-xs" onClick={() => setChoosing(true)}>
          {CHOOSE_FROM_LIST}
        </Button>
      </div>
      <Field id={`${ids}-shown`} label={FIELD_SHOWN_NAME} value={values.display_name} onChange={set('display_name')} />
      <Field id={`${ids}-size`} label={FIELD_SIZE} hint={FIELD_SIZE_HINT} value={values.context_window} onChange={set('context_window')} inputMode="numeric" />
      <div className="flex justify-end gap-2">
        <Button type="button" variant="ghost" size="sm" onClick={onCancel}>{CANCEL}</Button>
        <Button type="submit" variant="outline" size="sm" disabled={busy}>
          {busy && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
          {SAVE_DEPLOYMENT}
        </Button>
      </div>
      <ModelPopup
        open={choosing}
        onOpenChange={setChoosing}
        purpose="list"
        current={values.base_model ? { model_id: values.base_model, provider: null } : null}
        onPick={pick}
      />
    </form>
  )
}
