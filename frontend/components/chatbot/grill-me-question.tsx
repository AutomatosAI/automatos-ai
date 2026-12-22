'use client'

/** PRD-306 — one question of an interview card: its options as radios or checkboxes, and the person's own words. */
import type { ReactNode } from 'react'
import { Textarea } from '@/components/ui/textarea'
import { OTHER_TEXT_MAX } from '@/lib/chat/grill-me-card-part'
import { withOption, withOther, withOtherText, type QuestionDraft } from '@/lib/chat/grill-me-draft'
import { cn } from '@/lib/utils'
import type { GrillMeQuestion } from '@/types'

export const OTHER_LABEL = 'Other'
export const OTHER_TEXT_LABEL = 'Your own answer'
const SEVERAL = 'Choose all that apply.'
const SKIPPED = 'Skipped. Choose an answer to change that.'

export interface GrillMeQuestionFieldsProps {
  /** One name for the question's inputs, different on the page. */
  readonly name: string
  readonly question: GrillMeQuestion
  readonly draft: QuestionDraft
  readonly disabled: boolean
  readonly onChange: (next: (held: QuestionDraft) => QuestionDraft) => void
}

interface ChoiceProps {
  readonly name: string
  readonly several: boolean
  readonly checked: boolean
  readonly disabled: boolean
  readonly onPick: () => void
  readonly children: ReactNode
}

function Choice({ name, several, checked, disabled, onPick, children }: ChoiceProps) {
  return (
    <label
      className={cn(
        'flex cursor-pointer items-start gap-3 rounded-lg border px-3 py-2.5 text-sm transition-colors focus-within:ring-2 focus-within:ring-ring',
        checked ? 'border-primary bg-primary/5' : 'border-border bg-background hover:bg-muted/40',
      )}
    >
      <input
        type={several ? 'checkbox' : 'radio'}
        name={name}
        checked={checked}
        disabled={disabled}
        onChange={onPick}
        className="mt-0.5 h-4 w-4 shrink-0 accent-primary focus-visible:outline-none"
      />
      <span className="min-w-0 flex-1 break-words">{children}</span>
    </label>
  )
}

export function GrillMeQuestionFields({ name, question, draft, disabled, onChange }: GrillMeQuestionFieldsProps) {
  const shared = { name, several: question.multiSelect, disabled }
  return (
    <fieldset className="space-y-2">
      <legend className="break-words pb-1 text-sm font-medium text-foreground">{question.prompt}</legend>
      {question.multiSelect && <p className="text-xs text-muted-foreground">{SEVERAL}</p>}
      {question.options.map((option) => (
        <Choice
          key={option.id}
          {...shared}
          checked={draft.selected.includes(option.id)}
          onPick={() => onChange((held) => withOption(held, question, option.id))}
        >
          <span className="font-medium text-foreground">{option.label}</span>
          {option.recommended && (
            <span className="ml-2 rounded-full bg-primary/15 px-2 py-0.5 text-xs font-medium text-primary">Recommended</span>
          )}
          {option.rationale && <span className="mt-0.5 block text-xs text-muted-foreground">{option.rationale}</span>}
        </Choice>
      ))}
      {question.allowOther && (
        <Choice {...shared} checked={draft.other} onPick={() => onChange((held) => withOther(held, question))}>
          <span className="font-medium text-foreground">{OTHER_LABEL}</span>
        </Choice>
      )}
      {draft.other && (
        <div className="space-y-1">
          <Textarea
            aria-label={OTHER_TEXT_LABEL}
            value={draft.otherText}
            maxLength={OTHER_TEXT_MAX}
            disabled={disabled}
            rows={3}
            onChange={(event) => {
              const text = event.target.value
              onChange((held) => withOtherText(held, text))
            }}
          />
          <p className="text-right text-xs text-muted-foreground">{`${draft.otherText.length} / ${OTHER_TEXT_MAX}`}</p>
        </div>
      )}
      {draft.skipped && <p role="status" className="text-xs text-muted-foreground">{SKIPPED}</p>}
    </fieldset>
  )
}
