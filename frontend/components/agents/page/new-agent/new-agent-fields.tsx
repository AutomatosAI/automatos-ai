'use client'

/**
 * PRD-291 §4.6, O4 — the New agent form's text fields (Agent name, Description, Tags) and its Runtime
 * choice, drawn only while session mode is on.
 */
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import type { RuntimeKind } from '@/components/agents/runtime-section'
import { cn } from '@/lib/utils'
import {
  DESCRIPTION_LABEL, DESCRIPTION_PLACEHOLDER, NAME_LABEL, REQUIRED_HINT, RUNTIME_HINT, RUNTIME_LABEL, RUNTIME_WORDS,
  TAGS_LABEL, TAGS_PLACEHOLDER,
} from './new-agent-copy'
import { READABLE_CLASS } from '../tab-layout'
import type { NewAgentValues } from './new-agent-model'

const NAME_ID = 'new-agent-name'
const NAME_ERROR_ID = 'new-agent-name-error'
const DESCRIPTION_ID = 'new-agent-description'
const TAGS_ID = 'new-agent-tags'
const RUNTIME_NAME = 'new-agent-runtime'
const RUNTIMES: readonly RuntimeKind[] = ['api', 'cli']
const DESCRIPTION_ROWS = 3
const FIELD_CLASS = 'bg-secondary'

type SetValue = <K extends keyof NewAgentValues>(key: K, value: NewAgentValues[K]) => void

export interface NewAgentFieldsProps {
  readonly values: NewAgentValues
  /** The sentence beside Agent name when it is required and empty; null otherwise. */
  readonly nameError: string | null
  setValue: SetValue
}

export function NewAgentFields({ values, nameError, setValue }: NewAgentFieldsProps) {
  return (
    <>
      <div className="flex flex-col gap-2">
        <Label htmlFor={NAME_ID} className="flex items-center gap-1.5 text-[13px]">
          {NAME_LABEL} <span aria-hidden="true">*</span>
          <span className="text-xs font-normal text-muted-foreground">{REQUIRED_HINT}</span>
        </Label>
        <Input id={NAME_ID} className={FIELD_CLASS} value={values.name} required aria-invalid={nameError !== null}
          aria-describedby={nameError ? NAME_ERROR_ID : undefined} onChange={(e) => setValue('name', e.target.value)} />
        {nameError && <p id={NAME_ERROR_ID} role="alert" className="text-xs text-destructive">{nameError}</p>}
      </div>
      <div className="flex flex-col gap-2">
        <Label htmlFor={DESCRIPTION_ID} className="text-[13px]">{DESCRIPTION_LABEL}</Label>
        <Textarea id={DESCRIPTION_ID} className={`${FIELD_CLASS} ${READABLE_CLASS}`} rows={DESCRIPTION_ROWS} placeholder={DESCRIPTION_PLACEHOLDER}
          value={values.description} onChange={(e) => setValue('description', e.target.value)} />
      </div>
      <div className="flex flex-col gap-2">
        <Label htmlFor={TAGS_ID} className="text-[13px]">{TAGS_LABEL}</Label>
        <Input id={TAGS_ID} className={FIELD_CLASS} placeholder={TAGS_PLACEHOLDER} value={values.tags}
          onChange={(e) => setValue('tags', e.target.value)} />
      </div>
    </>
  )
}

export interface RuntimeChoiceProps {
  readonly value: RuntimeKind
  onChange(runtime: RuntimeKind): void
}

/** O4: one choice, API model or CLI session; the session's own fields are set later on the Model tab. */
export function RuntimeChoice({ value, onChange }: RuntimeChoiceProps) {
  return (
    <fieldset className="flex flex-col gap-2" data-testid="new-agent-runtime">
      <legend className="mb-2 text-[13px] font-medium text-foreground">{RUNTIME_LABEL}</legend>
      <div className="flex flex-wrap gap-2">
        {RUNTIMES.map((runtime) => (
          <label key={runtime}
            className={cn('relative flex h-10 cursor-pointer items-center rounded-md border px-3.5 text-sm text-foreground focus-within:ring-2 focus-within:ring-ring',
              value === runtime ? 'border-foreground bg-card' : 'border-border')}>
            <input type="radio" name={RUNTIME_NAME} value={runtime} checked={value === runtime}
              onChange={() => onChange(runtime)} className="absolute opacity-0" />
            {RUNTIME_WORDS[runtime]}
          </label>
        ))}
      </div>
      <p className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{RUNTIME_HINT}</p>
    </fieldset>
  )
}
