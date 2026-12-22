'use client'

/**
 * PRD-285 §5.4: the form that adds a model from your own server, or changes one already added.
 *
 * It asks what the platform cannot know for itself: how much the model reads (required),
 * the most it may write (optional), and whether it can use tools or read images. The name
 * can be typed, for a model the server did not list; an added model keeps its name.
 */
import { useState } from 'react'
import { Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Switch } from '@/components/ui/switch'
import type { OwnServerModelCreate, ServerModelFormTarget, ServerModelFormValues } from './own-server-types'
import { readModelValues } from './server-model-values'

interface ServerModelFormProps {
  target: ServerModelFormTarget
  busy: boolean
  onSave: (body: OwnServerModelCreate) => void
  onCancel: () => void
}

const CONTEXT_HINT = "The model's context size. Required."
const OUTPUT_HINT = 'Optional. Left empty, a quarter of what it reads, at most 4,096.'

export function ServerModelForm({ target, busy, onSave, onCancel }: ServerModelFormProps) {
  const [values, setValues] = useState<ServerModelFormValues>(target.values)
  const [formError, setFormError] = useState<string | null>(null)
  const set = (changes: Partial<ServerModelFormValues>) => setValues((prev) => ({ ...prev, ...changes }))

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    const read = readModelValues(values)
    if (!read.ok) {
      setFormError(read.error)
      return
    }
    setFormError(null)
    onSave(read.body)
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-4" data-testid="server-model-form">
      <div className="space-y-2">
        <Label htmlFor="own-model-name">Model name</Label>
        <Input
          id="own-model-name"
          placeholder="As your server calls it"
          value={values.model_id}
          onChange={(e) => set({ model_id: e.target.value })}
          disabled={target.mode === 'edit'}
          autoComplete="off"
        />
      </div>

      <TokenInput
        id="own-model-context"
        label="How much it reads (tokens)"
        hint={CONTEXT_HINT}
        value={values.context_window}
        onChange={(text) => set({ context_window: text })}
      />
      <TokenInput
        id="own-model-output"
        label="Most it may write (tokens)"
        hint={OUTPUT_HINT}
        value={values.max_output_tokens}
        onChange={(text) => set({ max_output_tokens: text })}
      />
      <SwitchRow
        id="own-model-tools"
        label="Can use tools"
        checked={values.supports_functions}
        onChange={(on) => set({ supports_functions: on })}
      />
      <SwitchRow
        id="own-model-images"
        label="Can read images"
        checked={values.supports_vision}
        onChange={(on) => set({ supports_vision: on })}
      />
      <SwitchRow
        id="own-model-reasoning"
        label="Thinks before it answers"
        checked={values.supports_reasoning}
        onChange={(on) => set({ supports_reasoning: on })}
      />

      {formError && (
        <p role="alert" className="text-sm text-destructive">
          {formError}
        </p>
      )}

      <div className="flex justify-end gap-2">
        <Button type="button" variant="outline" onClick={onCancel} disabled={busy}>
          Cancel
        </Button>
        <Button type="submit" disabled={busy}>
          {busy && <Loader2 className="h-4 w-4 mr-2 animate-spin" />}
          {target.mode === 'add' ? 'Add model' : 'Save'}
        </Button>
      </div>
    </form>
  )
}

interface TokenInputProps {
  id: string
  label: string
  hint: string
  value: string
  onChange: (text: string) => void
}

function TokenInput({ id, label, hint, value, onChange }: TokenInputProps) {
  return (
    <div className="space-y-2">
      <Label htmlFor={id}>{label}</Label>
      <Input id={id} inputMode="numeric" value={value} onChange={(e) => onChange(e.target.value)} autoComplete="off" />
      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  )
}

interface SwitchRowProps {
  id: string
  label: string
  checked: boolean
  onChange: (on: boolean) => void
}

function SwitchRow({ id, label, checked, onChange }: SwitchRowProps) {
  return (
    <div className="flex items-center justify-between rounded-md border border-border/30 px-3 py-2">
      <Label htmlFor={id}>{label}</Label>
      <Switch id={id} checked={checked} onCheckedChange={onChange} />
    </div>
  )
}
