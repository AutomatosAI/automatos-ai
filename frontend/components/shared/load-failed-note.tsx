'use client'

import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ErrorNote, type ErrorNoteText } from './error-note'

/**
 * A list that could not load says so and offers to try again. It is never drawn as an empty list. Draw it beside the
 * loading line, not instead of it: it keeps the last error while it tries again, so the keyboard keeps its place.
 */
export function LoadFailedNote({
  error,
  loading,
  onRetry,
}: {
  readonly error: ErrorNoteText | null
  readonly loading: boolean
  readonly onRetry: () => void
}) {
  const [last, setLast] = useState(error)
  useEffect(() => {
    if (error || !loading) setLast(error)
  }, [error, loading])
  return (
    <ErrorNote error={error ?? (loading ? last : null)} className="space-y-2 rounded-lg border border-destructive/40 bg-destructive/10 p-3">
      {/* Not `disabled` while it tries: that would drop the keyboard's place. */}
      <Button type="button" size="sm" variant="outline" aria-disabled={loading} onClick={() => { if (!loading) onRetry() }}>
        {loading ? 'Trying…' : 'Try again'}
      </Button>
    </ErrorNote>
  )
}
