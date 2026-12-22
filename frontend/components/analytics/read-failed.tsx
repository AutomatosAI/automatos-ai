'use client'

import { AlertTriangle, RotateCw } from 'lucide-react'

import { ErrorState } from '@/components/shared/error-state'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

const RETRY = 'Retry'
const CHECK_CONNECTION = 'Nothing was changed. Check your connection, then try again.'
/** Over figures some of which are a dash. */
export const SOME_FIGURES_FAILED = 'Some figures could not be read. They show a dash.'

/** The part of a query a tab needs to tell a failed read from an answer, and to ask again. */
export interface FigureRead {
  readonly isError: boolean
  readonly data?: unknown
  readonly refetch: () => unknown
}

/** The reads that failed and hold no earlier answer. */
export function failedOnes(reads: readonly FigureRead[]): FigureRead[] {
  return reads.filter((read) => read.isError && !read.data)
}

/** Ask every one of these reads again. */
export function askAgain(reads: readonly FigureRead[]): void {
  reads.forEach((read) => { void read.refetch() })
}

interface FailedProps {
  /** What did not load, in the plural or the singular: "Agent figures", "The spend by model". */
  readonly what: string
  readonly onRetry: () => void
}

/** In place of a whole tab, or a card's body, whose figures could not be read (PRD-315 3.5). */
export function FiguresFailed({ what, onRetry }: FailedProps) {
  return (
    <ErrorState title={`${what} did not load`} description={CHECK_CONNECTION} onRetry={onRetry} retryLabel={RETRY} />
  )
}

interface SomeFailedProps {
  readonly show: boolean | undefined
  readonly onRetry: () => void
  readonly className?: string
}

/** One line over a tab where some reads answered and some did not; nothing when all of them answered. */
export function SomeFiguresFailed({ show, onRetry, className }: SomeFailedProps) {
  if (!show) return null
  return (
    <div
      role="alert"
      className={cn('flex flex-wrap items-center gap-x-3 gap-y-2 rounded-lg border border-destructive/40 bg-card px-4 py-3', className)}
    >
      <AlertTriangle className="h-4 w-4 shrink-0 text-destructive" aria-hidden="true" />
      <p className="text-sm text-foreground">{SOME_FIGURES_FAILED}</p>
      <Button type="button" variant="outline" size="sm" className="ml-auto" onClick={onRetry}>
        <RotateCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
        {RETRY}
      </Button>
    </div>
  )
}
