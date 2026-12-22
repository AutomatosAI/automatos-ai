'use client'

import { Button } from '@/components/ui/button'

interface ListEndProps {
  /** How many are on screen, or how many a search has looked through. */
  readonly shown: number
  /** How many there are in all, as the server counts them; left out where the server does not say. */
  readonly total?: number
  readonly hasMore: boolean
  readonly busy?: boolean
  /** The list above is what matched among those loaded, so the figure is how many were looked through. */
  readonly filtered?: boolean
  readonly onMore: () => void
}

/** "Showing 20 of 340", "Showing the first 100", or for a search "Looked through 100 of 340 so far". */
function progressText(shown: number, total: number | undefined, filtered: boolean): string {
  const count = shown.toLocaleString()
  const of = total === undefined ? '' : ` of ${total.toLocaleString()}`
  if (filtered) return `Looked through ${count}${of} so far`
  return total === undefined ? `Showing the first ${count}` : `Showing ${count}${of}`
}

/**
 * PRD-315 3.8: the foot of a list that stops early. It says how much of the list has been read and brings more. A list
 * read whole draws nothing here.
 */
export function ListEnd({ shown, total, hasMore, busy = false, filtered = false, onMore }: ListEndProps) {
  if (!hasMore) return null
  return (
    <div className="flex flex-wrap items-center justify-center gap-3 py-2">
      <p role="status" className="text-sm text-muted-foreground">{progressText(shown, total, filtered)}</p>
      <Button type="button" variant="outline" size="sm" disabled={busy} onClick={onMore}>
        {busy ? 'Loading…' : 'Show more'}
      </Button>
    </div>
  )
}
