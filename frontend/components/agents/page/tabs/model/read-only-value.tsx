'use client'

/** PRD-290 US-108 — one field as a viewer reads it: its label, then its value as text with a dashed edge. */
import type { ReactNode } from 'react'

import { NOTHING } from './model-copy'

export interface ReadOnlyValueProps {
  readonly label: string
  readonly value: ReactNode
  readonly testId?: string
}

export function ReadOnlyValue({ label, value, testId }: ReadOnlyValueProps) {
  const empty = value === null || value === undefined || value === ''
  return (
    <div className="space-y-1">
      <p className="text-xs font-medium text-muted-foreground">{label}</p>
      <p className="min-h-[2.25rem] rounded-md border border-dashed border-border px-3 py-2 text-sm text-foreground" data-testid={testId}>
        {empty ? NOTHING : value}
      </p>
    </div>
  )
}
