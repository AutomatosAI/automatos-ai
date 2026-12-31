'use client'

import type { ReactNode } from 'react'

import type { ErrorText } from '@/lib/error-text'
import { cn } from '@/lib/utils'

export type ErrorNoteText = string | ErrorText

/** The words as they were sent, behind a closed "Details". Nothing when `message` already says them. */
export function ErrorDetails({ details, className }: { details?: string; className?: string }) {
  if (!details) return null
  return (
    <details className={cn('mt-1 text-xs', className)}>
      <summary className="cursor-pointer underline underline-offset-2">Details</summary>
      <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px]">{details}</pre>
    </details>
  )
}

export interface ErrorNoteProps {
  /** Nothing is drawn for null. */
  readonly error: ErrorNoteText | null | undefined
  readonly className?: string
  /** Drawn after the words: a "Try again" button, say. */
  readonly children?: ReactNode
}

/** One line for something that failed on part of a page. For a whole page or section, use `ErrorState`. */
export function ErrorNote({ error, className, children }: ErrorNoteProps) {
  if (!error) return null
  const { message, details } = typeof error === 'string' ? { message: error, details: undefined } : error
  return (
    <div className={cn('text-xs text-destructive', className)}>
      <p role="alert">{message}</p>
      <ErrorDetails details={details} />
      {children}
    </div>
  )
}
