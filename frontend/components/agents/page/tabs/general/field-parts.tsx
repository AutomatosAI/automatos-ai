'use client'

/** PRD-290 §4.3 — a General field's label (with its "Changed" mark) and its own message. */
import type { ReactNode } from 'react'

import { Label } from '@/components/ui/label'
import { CHANGED } from './general-copy'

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

/** A field's own message (the blank name), tied to the field by `id`. */
export function FieldMessage({ id, children }: { id: string; children: ReactNode }) {
  return <p id={id} role="alert" className="text-xs text-destructive">{children}</p>
}
