'use client'

/**
 * PRD-300 §5.13 (US-215) — the editor's field controls, in the design's look:
 * - `Field`: a label (12, semibold) over its control, with an optional line under it;
 * - `CommitText`: a label or words, changed when the person leaves the field or presses Enter (not on every key, so
 *   one change is one edit);
 * - `Segmented`: a short closed choice (the kind of chart, which direction is good), the app's toggle group in one
 *   bordered strip, the chosen one in `primary`. Each choice has its words; nothing rests on the colour.
 */
import { useId, useState, type KeyboardEvent, type ReactNode } from 'react'

import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'

const ENTER = 'Enter'
const LABEL = 'mb-1.5 block text-[12px] font-semibold text-foreground'
const SEGMENT =
  'h-7 rounded-none border-r border-border bg-card px-2.5 text-[12px] font-normal last:border-r-0 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground'

export function Field({ label, labelId, children, under }: { label: string; labelId?: string; children: ReactNode; under?: ReactNode }) {
  return (
    <div className="min-w-0">
      <span id={labelId} className={LABEL}>{label}</span>
      {children}
      {under}
    </div>
  )
}

export interface CommitTextProps {
  readonly label: string
  readonly value: string
  readonly maxLength: number
  readonly multiline?: boolean
  /** A number is typed (a target): the keyboard offers figures. */
  readonly numeric?: boolean
  readonly onCommit: (value: string) => void
}

export function CommitText({ label, value, maxLength, multiline = false, numeric = false, onCommit }: CommitTextProps) {
  const [text, setText] = useState(value)
  const commit = () => {
    if (text !== value) onCommit(text)
  }
  const onKeyDown = (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === ENTER) event.currentTarget.blur()
  }
  const shared = { 'aria-label': label, value: text, maxLength, onBlur: commit, className: 'text-[13px]' }
  return (
    <Field label={label}>
      {multiline ? (
        <Textarea {...shared} rows={3} onChange={(event) => setText(event.target.value)} />
      ) : (
        <Input {...shared} inputMode={numeric ? 'decimal' : undefined} onKeyDown={onKeyDown} onChange={(event) => setText(event.target.value)} />
      )}
    </Field>
  )
}

export interface SegmentedProps<T extends string> {
  readonly label: string
  readonly value: T
  readonly choices: Readonly<Record<T, string>>
  readonly onPick: (value: T) => void
}

export function Segmented<T extends string>({ label, value, choices, onPick }: SegmentedProps<T>) {
  const labelId = useId()
  const keys = Object.keys(choices).filter((key): key is T => key in choices)
  return (
    <Field label={label} labelId={labelId}>
      <ToggleGroup
        type="single"
        aria-labelledby={labelId}
        value={value}
        onValueChange={(picked) => {
          const chosen = keys.find((key) => key === picked)
          if (chosen !== undefined && chosen !== value) onPick(chosen)
        }}
        className="inline-flex justify-start gap-0 overflow-hidden rounded-md border border-border"
      >
        {keys.map((key) => (
          <ToggleGroupItem key={key} value={key} className={SEGMENT}>
            {choices[key]}
          </ToggleGroupItem>
        ))}
      </ToggleGroup>
    </Field>
  )
}
