/**
 * PRD-288 §11.4 — a list's pager on `next_cursor`: Next follows the cursor, Back returns to the page
 * before (the list keeps the cursors it came through). Drawn only when there is somewhere to go.
 */
import { ChevronLeft, ChevronRight } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { NEXT_PAGE, PREVIOUS_PAGE } from '@/lib/described-pages/labels'

interface PagerProps {
  readonly canGoBack: boolean
  readonly canGoOn: boolean
  readonly busy: boolean
  readonly onBack: () => void
  readonly onNext: () => void
}

export function Pager({ canGoBack, canGoOn, busy, onBack, onNext }: PagerProps) {
  if (!canGoBack && !canGoOn) return null
  return (
    <div className="flex justify-end gap-2">
      <Button type="button" size="sm" variant="outline" disabled={busy || !canGoBack} onClick={onBack}>
        <ChevronLeft className="mr-1 h-4 w-4" aria-hidden="true" />
        {PREVIOUS_PAGE}
      </Button>
      <Button type="button" size="sm" variant="outline" disabled={busy || !canGoOn} onClick={onNext}>
        {NEXT_PAGE}
        <ChevronRight className="ml-1 h-4 w-4" aria-hidden="true" />
      </Button>
    </div>
  )
}
