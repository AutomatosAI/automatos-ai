'use client'

/** PRD-290 §4.3, US-108 — a General field's label (with its "Changed" mark) and its read-only text. */
import type { ReactNode } from 'react'

import { Label } from '@/components/ui/label'
import { CHANGED, NOT_SET } from './general-copy'

/** A section's heading on the tab. */
export const SECTION_HEADING = 'font-serif text-xl font-medium text-foreground'

export interface FieldLabelProps {
  readonly htmlFor?: string
  readonly id?: string
  readonly changed: boolean
  /** Words beside the label, outside it (so the field's name stays the label alone): "Required". */
  readonly hint?: ReactNode
  readonly children: ReactNode
}

/** The label, and "Changed" beside it while the field differs from what was saved. */
export function FieldLabel({ htmlFor, id, changed, hint, children }: FieldLabelProps) {
  return (
    <div className="flex items-center gap-2">
      <Label htmlFor={htmlFor} id={id} className="text-[13px] font-medium text-foreground">{children}</Label>
      {hint}
      {changed && <span className="text-xs text-warning" data-testid="field-changed">{CHANGED}</span>}
    </div>
  )
}

/** A value as a viewer reads it: text with a dashed edge, never a box that looks editable. */
export function ReadOnlyText({ label, value, children }: { label: string; value?: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <span className="text-[13px] font-medium text-muted-foreground">{label}</span>
      <div
        className="min-h-[38px] w-full whitespace-pre-wrap rounded-md border border-dashed border-border px-3 py-2 text-sm leading-snug text-foreground"
        data-testid="read-only-value"
      >
        {children ?? (value || NOT_SET)}
      </div>
    </div>
  )
}

/** A field's own message (the blank name), tied to the field by `id`. */
export function FieldMessage({ id, children }: { id: string; children: ReactNode }) {
  return <p id={id} role="alert" className="text-xs text-destructive">{children}</p>
}
