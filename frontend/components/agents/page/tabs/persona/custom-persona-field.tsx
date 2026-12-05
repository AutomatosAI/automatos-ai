'use client'

/** PRD-291 §4.3 — the Custom persona's prompt, with its character count and, when Save would refuse, why. */
import { Textarea } from '@/components/ui/textarea'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { PROMPT_WIDTH_CLASS } from './persona-layout'
import { CUSTOM_HINT, CUSTOM_LABEL, CUSTOM_PLACEHOLDER, characterCount, startsFrom } from './persona-copy'

const FIELD_ID = 'agent-custom-persona'
const HINT_ID = `${FIELD_ID}-hint`
const REFUSAL_ID = `${FIELD_ID}-refusal`
const FIELD_ROWS = 16

export interface CustomPersonaFieldProps {
  readonly value: string
  /** The predefined persona the text started from, when there is one. */
  readonly startedFrom: string | null
  /** Why Save would refuse this text, or null. */
  readonly refusal: string | null
  onChange(value: string): void
}

export function CustomPersonaField({ value, startedFrom, refusal, onChange }: CustomPersonaFieldProps) {
  const describedBy = refusal ? `${HINT_ID} ${REFUSAL_ID}` : HINT_ID
  return (
    <div className={`flex flex-col gap-2 ${PROMPT_WIDTH_CLASS}`}>
      <label htmlFor={FIELD_ID} className="text-[13px] font-medium text-foreground">{CUSTOM_LABEL}</label>
      <p id={HINT_ID} className={`text-xs text-muted-foreground ${READABLE_CLASS}`}>{CUSTOM_HINT}</p>
      <Textarea
        id={FIELD_ID}
        rows={FIELD_ROWS}
        value={value}
        placeholder={CUSTOM_PLACEHOLDER}
        aria-describedby={describedBy}
        aria-invalid={refusal ? true : undefined}
        onChange={(event) => onChange(event.target.value)}
        className="bg-secondary text-sm leading-relaxed"
      />
      {refusal && <p id={REFUSAL_ID} role="alert" className="text-xs text-destructive">{refusal}</p>}
      <div className="flex justify-between gap-3">
        <span className="text-xs text-muted-foreground">{startedFrom ? startsFrom(startedFrom) : ''}</span>
        <span className="font-mono text-xs text-muted-foreground" data-testid="persona-char-count">{characterCount(value.length)}</span>
      </div>
    </div>
  )
}
