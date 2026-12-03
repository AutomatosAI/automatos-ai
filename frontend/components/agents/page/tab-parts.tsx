'use client'

/**
 * PRD-290 §4.3, US-108 — the small pieces the tabs draw the same way: a section's heading, one value as a viewer
 * reads it (its label, then its value as text with a dashed edge, never a box that looks editable), and a tab's
 * read that failed, with Retry. The hook that made the read logs the failure; this says it plainly.
 */
import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { NOT_SET, RETRY } from './agent-page-copy'

/** A section's heading on a tab. */
export const SECTION_HEADING = 'font-serif text-xl font-medium text-foreground'

const READ_ONLY_TEST_ID = 'read-only-value'

export interface ReadOnlyValueProps {
  readonly label: string
  /** The value as words; NOT_SET when empty. Ignored when `children` draws the value. */
  readonly value?: ReactNode
  readonly testId?: string
  readonly children?: ReactNode
}

export function ReadOnlyValue({ label, value, testId = READ_ONLY_TEST_ID, children }: ReadOnlyValueProps) {
  const shown = children ?? value
  const empty = shown === null || shown === undefined || shown === ''
  return (
    <div className="flex flex-col gap-2">
      <span className="text-[13px] font-medium text-muted-foreground">{label}</span>
      <div
        className="min-h-[38px] w-full whitespace-pre-wrap rounded-md border border-dashed border-border px-3 py-2 text-sm leading-snug text-foreground"
        data-testid={testId}
      >
        {empty ? NOT_SET : shown}
      </div>
    </div>
  )
}

export interface LoadFailedProps {
  /** What did not load, in a sentence that names no cause. */
  readonly message: string
  readonly onRetry: () => void
  readonly testId?: string
}

export function LoadFailed({ message, onRetry, testId }: LoadFailedProps) {
  return (
    <div className="flex flex-col items-start gap-2" data-testid={testId}>
      <p role="alert" className="text-sm text-destructive">{message}</p>
      <Button type="button" variant="outline" size="sm" onClick={onRetry}>{RETRY}</Button>
    </div>
  )
}
