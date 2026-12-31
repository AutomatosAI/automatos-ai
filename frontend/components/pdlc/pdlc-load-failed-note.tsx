'use client'

import { ErrorNote, type ErrorNoteText } from '@/components/shared'
import { Button } from '@/components/ui/button'

/** A list that could not load says so and offers to try again. It is never drawn as an empty list. */
export function LoadFailedNote({
  error,
  loading,
  onRetry,
}: {
  readonly error: ErrorNoteText | null
  readonly loading: boolean
  readonly onRetry: () => void
}) {
  return (
    <ErrorNote error={error} className="space-y-2 rounded-lg border border-destructive/40 bg-destructive/10 p-3">
      <Button type="button" size="sm" variant="outline" disabled={loading} onClick={onRetry}>
        {loading ? 'Trying…' : 'Try again'}
      </Button>
    </ErrorNote>
  )
}
