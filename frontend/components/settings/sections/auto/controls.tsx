'use client'

/**
 * PRD-293 US-404 — the controls Auto's rows use: a segmented choice (a radio group, as the frame draws the
 * thinking effort and the communication style), a select, a number and a time field, a text area and a switch
 * that takes part in Save. Each takes the row's ids, so its label names it.
 */
import type { ChangeEvent } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/settings/parts/chips'
import type { RowIds } from '@/components/settings/parts/setting-row'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { Textarea } from '@/components/ui/textarea'
import { OFF, ON } from '@/components/settings/parts/parts-copy'
import { cn } from '@/lib/utils'

export interface ChoiceOption {
  readonly value: string
  readonly label: string
}

const SEGMENT_CLASS = 'inline-flex h-[30px] items-center rounded-md border px-3 text-[13px] text-foreground disabled:cursor-not-allowed disabled:opacity-60'
const SELECT_CLASS = cn('h-9 max-w-[280px] rounded-lg border border-border bg-background px-2.5 text-[13px] text-foreground', FOCUS_RING, TOUCH_TARGET)
const NUMBER_CLASS = 'h-9 w-28 text-[13px]'
const TIME_CLASS = 'h-9 w-32 text-[13px]'
const TEXT_CLASS = 'h-9 w-56 text-[13px]'

interface ChoiceProps {
  readonly ids: RowIds
  readonly options: readonly ChoiceOption[]
  readonly value: string
  readonly onChange: (value: string) => void
}

/** One of a few options, side by side; the chosen one is marked in words for a screen reader (`aria-checked`). */
export function Choice({ ids, options, value, onChange }: ChoiceProps) {
  return (
    <div role="radiogroup" aria-labelledby={ids.labelId} aria-describedby={ids.helpId}
      className="inline-flex flex-wrap gap-0.5 rounded-lg border border-border bg-secondary p-0.5">
      {options.map((option) => {
        const chosen = option.value === value
        return (
          <button
            key={option.value} type="button" role="radio" aria-checked={chosen} disabled={ids.disabled}
            onClick={() => onChange(option.value)}
            className={cn(SEGMENT_CLASS, FOCUS_RING, TOUCH_TARGET, chosen ? 'border-border bg-card font-semibold' : 'border-transparent bg-transparent')}
          >
            {option.label}
          </button>
        )
      })}
    </div>
  )
}

interface SelectProps {
  readonly ids: RowIds
  readonly options: readonly ChoiceOption[]
  readonly value: string
  readonly onChange: (value: string) => void
}

export function SelectControl({ ids, options, value, onChange }: SelectProps) {
  return (
    <select id={ids.controlId} aria-describedby={ids.helpId} className={SELECT_CLASS} value={value}
      disabled={ids.disabled} onChange={(event) => onChange(event.target.value)}>
      {options.map((option) => <option key={option.value} value={option.value}>{option.label}</option>)}
    </select>
  )
}

interface FieldProps {
  readonly ids: RowIds
  readonly value: string
  readonly onChange: (value: string) => void
  readonly placeholder?: string
  readonly invalid?: boolean
}

function changed(onChange: (value: string) => void) {
  return (event: ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => onChange(event.target.value)
}

interface NumberProps extends Omit<FieldProps, 'value' | 'placeholder'> {
  /** The number shown, or text as typed; empty when there is none. */
  readonly value: number | string
  readonly step?: string
}

/** A number field: the caller reads what was typed. */
export function NumberControl({ ids, value, onChange, invalid, step }: NumberProps) {
  return (
    <Input id={ids.controlId} type="number" inputMode="decimal" step={step} aria-describedby={ids.helpId}
      aria-invalid={invalid || undefined} className={NUMBER_CLASS} value={value} onChange={changed(onChange)} />
  )
}

export function TimeControl({ ids, value, onChange }: FieldProps) {
  return <Input id={ids.controlId} type="time" aria-describedby={ids.helpId} className={TIME_CLASS} value={value} onChange={changed(onChange)} />
}

export function TextControl({ ids, value, onChange, placeholder }: FieldProps) {
  return (
    <Input id={ids.controlId} aria-describedby={ids.helpId} className={TEXT_CLASS} value={value}
      placeholder={placeholder} onChange={changed(onChange)} />
  )
}

export function AreaControl({ ids, value, onChange, placeholder }: FieldProps) {
  return (
    <Textarea id={ids.controlId} aria-describedby={ids.helpId} rows={6} className="w-[min(420px,100%)] font-mono text-[13px]"
      value={value} placeholder={placeholder} onChange={changed(onChange)} />
  )
}

interface ToggleProps {
  readonly ids: RowIds
  readonly checked: boolean
  readonly onChange: (checked: boolean) => void
}

/** A switch whose change waits for the section's Save, with its state in words beside it. */
export function ToggleControl({ ids, checked, onChange }: ToggleProps) {
  return (
    <>
      <span className="min-w-[22px] text-right text-[12.5px] font-medium text-foreground">{checked ? ON : OFF}</span>
      <Switch id={ids.controlId} aria-describedby={ids.helpId} checked={checked} disabled={ids.disabled}
        onCheckedChange={onChange} className={cn('data-[state=checked]:bg-success', FOCUS_RING)} />
    </>
  )
}
